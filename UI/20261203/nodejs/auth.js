// auth.js
const express = require('express');
const router = express.Router();
const crypto = require('crypto');
const nodemailer = require('nodemailer');
const pool = require('./database.js');
const activeSessions = new Map();
const SESSION_TTL_MS = 12 * 60 * 60 * 1000;

// 儲存 Email 驗證碼的暫存快取 (記憶體 Map)
const resetCodeStore = new Map();

// 設定 Nodemailer 郵件傳輸
const transporter = nodemailer.createTransport({
    service: 'gmail',
    auth: {
        user: process.env.SMTP_USER,
        pass: process.env.SMTP_PASS
    }
});

// ==================== 自動建立預設帳密 ====================
const DEFAULT_USER = {
    email: 'informationengineering.learn@gmail.com',
    password: 'admin'
};

async function initDefaultUser() {
    try {
        const [adminColumns] = await pool.execute("SHOW COLUMNS FROM users LIKE 'is_admin'");
        if (adminColumns.length === 0) {
            await pool.execute('ALTER TABLE users ADD COLUMN is_admin TINYINT(1) NOT NULL DEFAULT 0');
        }
        const [swapColumns] = await pool.execute("SHOW COLUMNS FROM users LIKE 'pref_double_click_swap'");
        if (swapColumns.length === 0) {
            await pool.execute(
                'ALTER TABLE users ADD COLUMN pref_double_click_swap TINYINT(1) NOT NULL DEFAULT 0'
            );
        }
        const [welcomeGuideColumns] = await pool.execute("SHOW COLUMNS FROM users LIKE 'pref_skip_welcome_guide'");
        if (welcomeGuideColumns.length === 0) {
            await pool.execute(
                'ALTER TABLE users ADD COLUMN pref_skip_welcome_guide TINYINT(1) NOT NULL DEFAULT 0'
            );
        }
        await pool.execute(`
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash CHAR(64) PRIMARY KEY,
                user_id BIGINT NOT NULL,
                expires_at BIGINT UNSIGNED NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_auth_sessions_user_id (user_id),
                INDEX idx_auth_sessions_expires_at (expires_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        `);
        await pool.execute('DELETE FROM auth_sessions WHERE expires_at <= ?', [Date.now()]);

        // 以 email 欄位檢查
        const [rows] = await pool.execute('SELECT * FROM users WHERE email = ?', [DEFAULT_USER.email]);
        if (rows.length === 0) {
            await pool.execute(
                'INSERT INTO users (email, username, password, is_admin) VALUES (?, ?, ?, 1)',
                [DEFAULT_USER.email, null, DEFAULT_USER.password]
            );
            console.log(`✅ 預設測試帳號已建立: ${DEFAULT_USER.email}`);
        } else {
            await pool.execute('UPDATE users SET is_admin = 1 WHERE email = ?', [DEFAULT_USER.email]);
            console.log(`ℹ️ 預設測試帳號已存在: ${DEFAULT_USER.email}`);
        }
    } catch (err) {
        console.error('❌ 初始化預設帳號失敗 (請確認 MySQL 欄位設定):', err.message);
    }
}

// 伺服器啟動載入模組時自動執行
const databaseReady = initDefaultUser();
// ========================================================

function getBearerToken(req) {
    const match = /^Bearer\s+(.+)$/i.exec(req.get('authorization') || '');
    return match ? match[1].trim() : '';
}

async function createSession(user) {
    const token = crypto.randomBytes(32).toString('hex');
    const expiresAt = new Date(Date.now() + SESSION_TTL_MS);
    const sessionUser = {
        id: user.id,
        email: user.email,
        username: user.username || '',
        name: user.username || user.email.split('@')[0],
        is_admin: Number(user.is_admin) === 1,
        prefSkipWelcomeGuide: !!user.pref_skip_welcome_guide
    };
    const tokenHash = crypto.createHash('sha256').update(token).digest('hex');
    await pool.execute(
        'INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)',
        [tokenHash, user.id, expiresAt.getTime()]
    );
    activeSessions.set(token, { user: sessionUser, expiresAt: expiresAt.getTime() });
    return { token, user: sessionUser };
}

async function getSession(token) {
    if (!token) return null;
    const session = activeSessions.get(token);
    if (session && session.expiresAt > Date.now()) return session;
    if (session) {
        activeSessions.delete(token);
    }

    const tokenHash = crypto.createHash('sha256').update(token).digest('hex');
    const [rows] = await pool.execute(
        `SELECT u.id, u.email, u.username, u.is_admin, u.pref_skip_welcome_guide, s.expires_at
         FROM auth_sessions s
         JOIN users u ON u.id = s.user_id
         WHERE s.token_hash = ? AND s.expires_at > ?
         LIMIT 1`,
        [tokenHash, Date.now()]
    );
    if (rows.length === 0) return null;

    const user = rows[0];
    const restoredSession = {
        user: {
            id: user.id,
            email: user.email,
            username: user.username || '',
            name: user.username || user.email.split('@')[0],
            is_admin: Number(user.is_admin) === 1,
            prefSkipWelcomeGuide: !!user.pref_skip_welcome_guide
        },
        expiresAt: Number(user.expires_at)
    };
    activeSessions.set(token, restoredSession);
    return restoredSession;
}

router.get('/session', async (req, res) => {
    try {
        await databaseReady;
        const session = await getSession(getBearerToken(req));
        if (!session) return res.status(401).json({ success: false, message: '登入已失效' });
        res.json({ success: true, user: session.user });
    } catch (error) {
        console.error('❌ 驗證登入 session 失敗:', error.message);
        res.status(503).json({ success: false, message: '登入服務暫時無法使用' });
    }
});

router.post('/logout', async (req, res) => {
    try {
        const token = getBearerToken(req);
        activeSessions.delete(token);
        if (token) {
            const tokenHash = crypto.createHash('sha256').update(token).digest('hex');
            await pool.execute('DELETE FROM auth_sessions WHERE token_hash = ?', [tokenHash]);
        }
        res.json({ success: true });
    } catch (error) {
        res.status(500).json({ success: false, message: '登出失敗' });
    }
});

// 1. 會員註冊 (以 email 為主)
router.post('/register', async (req, res) => {
    try {
        await databaseReady;
        const { email, password } = req.body;
        const targetEmail = (email || '').trim();
        const pwd = (password || '').trim();

        console.log(`📝 收到註冊請求: Email=[${targetEmail}]`);

        if (!targetEmail || !targetEmail.includes('@')) {
            return res.status(400).json({ success: false, message: '請輸入正確的電子郵件格式！' });
        }

        if (pwd.length < 6) {
            return res.status(400).json({ success: false, message: '密碼長度至少需要 6 碼！' });
        }

        // 檢查 Email 是否已存在
        const [existingUser] = await pool.execute('SELECT * FROM users WHERE email = ?', [targetEmail]);
        if (existingUser.length > 0) {
            console.log(`⚠️ 註冊失敗: Email [${targetEmail}] 已被註冊`);
            return res.status(400).json({ success: false, message: '此電子郵件已被註冊！' });
        }

        // 寫入資料庫：email, username (預設為 null), password
        const sql = 'INSERT INTO users (email, username, password, is_admin) VALUES (?, NULL, ?, 0)';
        const [insertResult] = await pool.execute(sql, [targetEmail, pwd]);
        
        console.log(`✅ Email [${targetEmail}] 註冊成功！新使用者 ID: ${insertResult.insertId}`);
        res.json({ success: true, message: '註冊成功！' });

    } catch (error) {
        console.error('❌ 註冊資料庫寫入異常:', error);
        res.status(500).json({ success: false, message: '註冊失敗: ' + error.message });
    }
});

// 2. 會員登入 (以 email 和 password 為主)
router.post('/login', async (req, res) => {
    try {
        await databaseReady;
        const { email, username, password } = req.body;
        // 兼容前端傳入 email 或 username 參數
        const account = (email || username || '').trim();
        const inputPwd = (password || '').trim();

        console.log(`🔍 收到登入請求: 帳號=[${account}]`);

        if (!account || !inputPwd) {
            return res.status(400).json({ success: false, message: 'Email 或密碼不能為空！' });
        }

        // 依 email 欄位查詢使用者
        const [users] = await pool.execute('SELECT * FROM users WHERE email = ?', [account]);

        if (users.length === 0) {
            return res.status(401).json({ success: false, message: '找不到此帳號！' });
        }

        const user = users[0];

        // 比對密碼
        if (String(user.password).trim() !== inputPwd) {
            console.log(`❌ 密碼不符: 輸入密碼錯誤`);
            return res.status(401).json({ success: false, message: '帳號或密碼錯誤！' });
        }

        const session = await createSession(user);
        console.log(`✅ 使用者 [${account}] 登入成功！`);
        res.json({
            success: true,
            message: '登入成功！',
            token: session.token,
            user: session.user
        });
    } catch (error) {
        console.error('❌ 登入 API 異常:', error);
        res.status(500).json({ success: false, message: error.message });
    }
});

// 3. 發送忘記密碼驗證碼
router.post('/send-reset-code', async (req, res) => {
    const { email } = req.body;
    const targetEmail = (email || '').trim();

    if (!targetEmail || !targetEmail.includes('@')) {
        return res.status(400).json({ success: false, message: '無效的電子郵件格式' });
    }

    // A. 查詢 Email 是否存在
    let users;
    try {
        const [rows] = await pool.execute('SELECT * FROM users WHERE email = ?', [targetEmail]);
        users = rows;
    } catch (dbError) {
        console.error('❌ 資料庫連線或查詢失敗:', dbError.message);
        return res.status(500).json({ success: false, message: '資料庫連線失敗，請稍後再試' });
    }

    if (users.length === 0) {
        return res.status(404).json({ success: false, message: '該電子郵件尚未註冊' });
    }

    // B. 發送頻率限制 (60秒冷卻)
    const now = Date.now();
    const existing = resetCodeStore.get(targetEmail);
    if (existing && (now - existing.lastSent < 60 * 1000)) {
        return res.status(429).json({ success: false, message: '請求過於頻繁，請於 60 秒後再試' });
    }

    // C. 產生 6 位數隨機數字與 10 分鐘有效期限
    const code = crypto.randomInt(100000, 999999).toString();
    const expiresAt = now + 10 * 60 * 1000;

    resetCodeStore.set(targetEmail, {
        code,
        expiresAt,
        attempts: 0,
        lastSent: now
    });

    // D. 發送郵件
    try {
        await transporter.sendMail({
            from: `"語手同行" <${process.env.SMTP_USER}>`,
            to: targetEmail,
            subject: '【語手同行】重設密碼驗證碼',
            html: `
                <div style="font-family: sans-serif; max-width: 480px; margin: auto; padding: 24px; border: 1px solid #e2e8f0; border-radius: 8px;">
                    <h2 style="color: #0f172a;">語手同行 - 密碼重設</h2>
                    <p style="color: #475569;">您好，我們收到了您的密碼重設請求。請在驗證欄位輸入下方 6 位數驗證碼：</p>
                    <div style="font-size: 30px; font-weight: bold; letter-spacing: 6px; color: #0284c7; text-align: center; margin: 24px 0;">
                        ${code}
                    </div>
                    <p style="color: #64748b; font-size: 13px;">驗證碼有效期限為 10 分鐘。若非本人操作，請忽略此郵件。</p>
                </div>
            `
        });

        res.json({ success: true, message: '驗證碼已寄出' });
    } catch (mailError) {
        console.error('❌ 郵件發送失敗:', mailError.message);
        res.status(500).json({ success: false, message: '郵件發送失敗，請確認 SMTP 設定' });
    }
});

// 4. 校驗驗證碼並重設密碼
router.post('/reset-password', async (req, res) => {
    try {
        const { email, code, newPassword } = req.body;
        const targetEmail = (email || '').trim();

        if (!targetEmail || !code || !newPassword) {
            return res.status(400).json({ success: false, message: '請填寫所有必填欄位' });
        }

        if (newPassword.length < 6) {
            return res.status(400).json({ success: false, message: '密碼長度須至少為 6 個字元' });
        }

        const record = resetCodeStore.get(targetEmail);
        const now = Date.now();

        if (!record || record.expiresAt < now) {
            return res.status(400).json({ success: false, message: '驗證碼已過期或不存在，請重新索取' });
        }

        if (record.attempts >= 5) {
            resetCodeStore.delete(targetEmail);
            return res.status(400).json({ success: false, message: '錯誤次數過多，驗證碼已失效' });
        }

        if (record.code !== code.trim()) {
            record.attempts++;
            return res.status(400).json({ success: false, message: '驗證碼錯誤' });
        }

        // 更新資料庫密碼（以 email 為條件）
        const sql = 'UPDATE users SET password = ? WHERE email = ?';
        await pool.execute(sql, [newPassword, targetEmail]);

        // 作廢驗證碼
        resetCodeStore.delete(targetEmail);

        res.json({ success: true, message: '密碼重設成功！' });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// 5. 取得使用者資料 (名稱、頭像、偏好設定)
router.get('/profile', async (req, res) => {
    try {
        await databaseReady;
        const email = req.query.email;
        if (!email) {
            return res.status(400).json({ success: false, message: '請提供 Email 參數' });
        }

        const [users] = await pool.execute(
             `SELECT id, email, username, avatar, is_admin, pref_enter_to_send, pref_notification_sound,
                    pref_double_click_swap, pref_skip_welcome_guide
             FROM users WHERE email = ?`,
            [email]
        );

        if (users.length === 0) {
            return res.status(404).json({ success: false, message: '找不到該使用者' });
        }

        const user = users[0];
        res.json({
            success: true,
            user: {
                id: user.id,
                email: user.email,
                username: user.username || '',
                avatar: user.avatar || null,
                is_admin: Number(user.is_admin) === 1,
                prefEnterToSend: !!user.pref_enter_to_send,
                prefNotificationSound: !!user.pref_notification_sound,
                prefDoubleClickSwap: !!user.pref_double_click_swap,
                prefSkipWelcomeGuide: !!user.pref_skip_welcome_guide
            }
        });
    } catch (error) {
        console.error('❌ 取得個人資料失敗:', error);
        res.status(500).json({ success: false, message: error.message });
    }
});

// 6. 更新使用者資料 (全部欄位皆為選填，有傳才更新)
//    可更新：username、avatar、prefEnterToSend、prefNotificationSound、prefDoubleClickSwap、prefSkipWelcomeGuide
router.put('/profile', async (req, res) => {
    try {
        await databaseReady;
        const {
            email,
            username,
            avatar,
            prefEnterToSend,
            prefNotificationSound,
            prefDoubleClickSwap,
            prefSkipWelcomeGuide
        } = req.body;

        if (!email) {
            return res.status(400).json({ success: false, message: '缺少 Email 識別' });
        }

        const fields = [];
        const values = [];

        // 使用者名稱
        if (username !== undefined) {
            const newUsername = (username || '').trim();
            if (newUsername.length < 2 || newUsername.length > 20) {
                return res.status(400).json({ success: false, message: '使用者名稱需介於 2 至 20 個字元' });
            }
            fields.push('username = ?');
            values.push(newUsername);
        }

        // 頭像 (base64 data URL；傳 null 代表移除頭像)
        if (avatar !== undefined) {
            if (avatar !== null) {
                const valid = typeof avatar === 'string'
                    && /^data:image\/(png|jpeg|webp);base64,/.test(avatar)
                    && avatar.length <= 3000000;
                if (!valid) {
                    return res.status(400).json({ success: false, message: '頭像格式不支援或檔案過大' });
                }
            }
            fields.push('avatar = ?');
            values.push(avatar);
        }

        // 偏好設定：Enter 鍵直接送出
        if (prefEnterToSend !== undefined) {
            if (typeof prefEnterToSend !== 'boolean') {
                return res.status(400).json({ success: false, message: 'prefEnterToSend 必須為布林值' });
            }
            fields.push('pref_enter_to_send = ?');
            values.push(prefEnterToSend ? 1 : 0);
        }

        // 偏好設定：翻譯完成提示音
        if (prefNotificationSound !== undefined) {
            if (typeof prefNotificationSound !== 'boolean') {
                return res.status(400).json({ success: false, message: 'prefNotificationSound 必須為布林值' });
            }
            fields.push('pref_notification_sound = ?');
            values.push(prefNotificationSound ? 1 : 0);
        }

        // 偏好設定：雙擊浮動子畫面交換主副視圖
        if (prefDoubleClickSwap !== undefined) {
            if (typeof prefDoubleClickSwap !== 'boolean') {
                return res.status(400).json({ success: false, message: 'prefDoubleClickSwap 必須為布林值' });
            }
            fields.push('pref_double_click_swap = ?');
            values.push(prefDoubleClickSwap ? 1 : 0);
        }

        // 偏好設定：下次登入時不再自動顯示新手導覽
        if (prefSkipWelcomeGuide !== undefined) {
            if (typeof prefSkipWelcomeGuide !== 'boolean') {
                return res.status(400).json({ success: false, message: 'prefSkipWelcomeGuide 必須為布林值' });
            }
            fields.push('pref_skip_welcome_guide = ?');
            values.push(prefSkipWelcomeGuide ? 1 : 0);
        }

        if (fields.length === 0) {
            return res.status(400).json({ success: false, message: '沒有需要更新的欄位' });
        }

        values.push(email);
        const [result] = await pool.execute(
            `UPDATE users SET ${fields.join(', ')} WHERE email = ?`,
            values
        );

        if (result.affectedRows === 0) {
            return res.status(404).json({ success: false, message: '找不到該使用者' });
        }

        console.log(`✅ 已更新使用者 [${email}] 資料: ${fields.map(f => f.split(' ')[0]).join(', ')}`);
        res.json({ success: true, message: '資料更新成功！' });
    } catch (error) {
        console.error('❌ 更新個人資料失敗:', error);
        res.status(500).json({ success: false, message: error.message });
    }
});

// 7. 修改密碼 (需驗證目前密碼)
router.post('/change-password', async (req, res) => {
    try {
        const { email, oldPassword, newPassword } = req.body;
        const targetEmail = (email || '').trim();
        const oldPwd = (oldPassword || '').trim();
        const newPwd = (newPassword || '').trim();

        if (!targetEmail || !oldPwd || !newPwd) {
            return res.status(400).json({ success: false, message: '請填寫目前密碼與新密碼' });
        }

        if (newPwd.length < 6) {
            return res.status(400).json({ success: false, message: '新密碼長度須至少為 6 個字元' });
        }

        if (newPwd === oldPwd) {
            return res.status(400).json({ success: false, message: '新密碼不可與目前密碼相同' });
        }

        const [users] = await pool.execute('SELECT password FROM users WHERE email = ?', [targetEmail]);
        if (users.length === 0) {
            return res.status(404).json({ success: false, message: '找不到該使用者' });
        }

        // 驗證目前密碼 (與登入邏輯一致)
        if (String(users[0].password).trim() !== oldPwd) {
            console.log(`❌ 修改密碼失敗: [${targetEmail}] 目前密碼不正確`);
            return res.status(401).json({ success: false, message: '目前密碼不正確' });
        }

        await pool.execute('UPDATE users SET password = ? WHERE email = ?', [newPwd, targetEmail]);

        console.log(`✅ 使用者 [${targetEmail}] 已修改密碼`);
        res.json({ success: true, message: '密碼已更新！' });
    } catch (error) {
        console.error('❌ 修改密碼失敗:', error);
        res.status(500).json({ success: false, message: error.message });
    }
});

module.exports = router;

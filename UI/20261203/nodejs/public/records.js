// 歷史紀錄 API：對話與訊息皆以登入者 email 對應的 user_id 保存。
const express = require('express');
const router = express.Router();
const pool = require('../database.js');

const SIGN_SOURCE = '手語辨識轉文字';

async function initRecordTables() {
    try {
        await pool.execute(`
            CREATE TABLE IF NOT EXISTS record_conversations (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                title VARCHAR(100) NOT NULL,
                pinned TINYINT(1) NOT NULL DEFAULT 0,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_user_created (user_id, created_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        `);
        await pool.execute(`
            CREATE TABLE IF NOT EXISTS record_messages (
                id INT AUTO_INCREMENT PRIMARY KEY,
                conversation_id INT NOT NULL,
                sender ENUM('me','ai') NOT NULL,
                name VARCHAR(50) NOT NULL,
                source VARCHAR(50) NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_conv (conversation_id, id),
                CONSTRAINT fk_record_conv FOREIGN KEY (conversation_id)
                    REFERENCES record_conversations(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        `);
        console.log('✅ 歷史紀錄資料表已就緒 (record_conversations / record_messages)');
    } catch (err) {
        console.error('❌ 建立歷史紀錄資料表失敗:', err.message);
    }
}
initRecordTables();

function pad(n) { return String(n).padStart(2, '0'); }

function formatTime(value) {
    const date = value instanceof Date ? value : new Date(value);
    return `${date.getFullYear()}/${pad(date.getMonth() + 1)}/${pad(date.getDate())} ` +
        `${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

async function getUserId(email) {
    const target = String(email || '').trim();
    if (!target) return null;
    const [rows] = await pool.execute('SELECT id FROM users WHERE email = ?', [target]);
    return rows.length ? rows[0].id : null;
}

function makeTitle(content) {
    const chars = Array.from(content.replace(/\s+/g, ' ').trim());
    return chars.length > 20 ? chars.slice(0, 20).join('') + '…' : chars.join('');
}

async function requireUser(req, res, email) {
    if (!email) {
        res.status(400).json({ success: false, message: '缺少 Email 識別' });
        return null;
    }
    const userId = await getUserId(email);
    if (!userId) {
        res.status(404).json({ success: false, message: '找不到該使用者' });
        return null;
    }
    return userId;
}

router.get('/', async (req, res) => {
    try {
        const userId = await requireUser(req, res, req.query.email);
        if (!userId) return;

        const q = String(req.query.q || '').trim();
        const params = [SIGN_SOURCE, userId];
        let where = 'c.user_id = ?';
        if (q) {
            const like = `%${q.replace(/[\\%_]/g, '\\$&')}%`;
            where += ` AND (c.title LIKE ? OR EXISTS (
                SELECT 1 FROM record_messages s
                WHERE s.conversation_id = c.id AND s.content LIKE ?))`;
            params.push(like, like);
        }

        const [rows] = await pool.execute(
            `SELECT c.id, c.title, c.pinned, c.created_at,
                    (SELECT COUNT(*) FROM record_messages m WHERE m.conversation_id = c.id) AS message_count,
                    (SELECT m.content FROM record_messages m WHERE m.conversation_id = c.id
                        ORDER BY m.id DESC LIMIT 1) AS preview,
                    (SELECT COUNT(*) FROM record_messages m WHERE m.conversation_id = c.id
                        AND m.source = ?) AS sign_count
             FROM record_conversations c
             WHERE ${where}
             ORDER BY c.pinned DESC, c.created_at DESC, c.id DESC`,
            params
        );

        res.json({
            success: true,
            records: rows.map(row => ({
                id: row.id,
                title: row.title,
                time: formatTime(row.created_at),
                preview: row.preview || '',
                pinned: !!row.pinned,
                hasSign: Number(row.sign_count) > 0,
                messageCount: Number(row.message_count)
            }))
        });
    } catch (err) {
        console.error('❌ 取得歷史紀錄失敗:', err);
        res.status(500).json({ success: false, message: err.message });
    }
});

router.post('/messages', async (req, res) => {
    try {
        const { email, conversationId, sender, name, source, content } = req.body;
        const userId = await requireUser(req, res, email);
        if (!userId) return;

        const text = String(content || '').trim();
        if (!text) return res.status(400).json({ success: false, message: '訊息內容不可為空' });
        if (text.length > 2000) return res.status(400).json({ success: false, message: '訊息內容過長' });
        if (sender !== 'me' && sender !== 'ai') {
            return res.status(400).json({ success: false, message: 'sender 必須為 me 或 ai' });
        }

        const safeName = String(name || (sender === 'me' ? '我' : 'AI 手語翻譯')).slice(0, 50);
        const safeSource = String(source || '').slice(0, 50);
        let convId = Number(conversationId) || null;

        if (convId) {
            const [own] = await pool.execute(
                'SELECT id FROM record_conversations WHERE id = ? AND user_id = ?',
                [convId, userId]
            );
            if (own.length === 0) return res.status(404).json({ success: false, message: '找不到該筆對話' });
        } else {
            const [created] = await pool.execute(
                'INSERT INTO record_conversations (user_id, title) VALUES (?, ?)',
                [userId, makeTitle(text)]
            );
            convId = created.insertId;
        }

        const [inserted] = await pool.execute(
            'INSERT INTO record_messages (conversation_id, sender, name, source, content) VALUES (?, ?, ?, ?, ?)',
            [convId, sender, safeName, safeSource, text]
        );
        res.json({ success: true, conversationId: convId, messageId: inserted.insertId });
    } catch (err) {
        console.error('❌ 寫入歷史訊息失敗:', err);
        res.status(500).json({ success: false, message: err.message });
    }
});

router.get('/:id', async (req, res) => {
    try {
        const userId = await requireUser(req, res, req.query.email);
        if (!userId) return;

        const [convs] = await pool.execute(
            'SELECT id, title, pinned, created_at FROM record_conversations WHERE id = ? AND user_id = ?',
            [req.params.id, userId]
        );
        if (convs.length === 0) return res.status(404).json({ success: false, message: '找不到該筆紀錄' });

        const [msgs] = await pool.execute(
            'SELECT sender, name, source, content, created_at FROM record_messages WHERE conversation_id = ? ORDER BY id ASC',
            [req.params.id]
        );
        const conversation = convs[0];
        res.json({
            success: true,
            record: {
                id: conversation.id,
                title: conversation.title,
                time: formatTime(conversation.created_at),
                pinned: !!conversation.pinned,
                hasSign: msgs.some(msg => msg.source === SIGN_SOURCE),
                dialogue: msgs.map(msg => ({
                    sender: msg.sender,
                    name: msg.name,
                    source: msg.source,
                    text: msg.content,
                    time: formatTime(msg.created_at)
                }))
            }
        });
    } catch (err) {
        console.error('❌ 取得對話內容失敗:', err);
        res.status(500).json({ success: false, message: err.message });
    }
});

// 更新釘選狀態或對話名稱
router.patch('/:id', async (req, res) => {
    try {
        const { email, pinned, title } = req.body;
        const userId = await requireUser(req, res, email);
        if (!userId) return;

        const fields = [];
        const values = [];

        if (pinned !== undefined) {
            if (typeof pinned !== 'boolean') {
                return res.status(400).json({ success: false, message: 'pinned 必須為布林值' });
            }
            fields.push('pinned = ?');
            values.push(pinned ? 1 : 0);
        }

        if (title !== undefined) {
            const nextTitle = String(title).trim();
            const titleLength = Array.from(nextTitle).length;
            if (titleLength < 1 || titleLength > 100) {
                return res.status(400).json({ success: false, message: '對話名稱需介於 1 至 100 個字元' });
            }
            fields.push('title = ?');
            values.push(nextTitle);
        }

        if (fields.length === 0) {
            return res.status(400).json({ success: false, message: '沒有需要更新的欄位' });
        }

        values.push(req.params.id, userId);
        const [result] = await pool.execute(
            `UPDATE record_conversations SET ${fields.join(', ')} WHERE id = ? AND user_id = ?`,
            values
        );
        if (result.affectedRows === 0) return res.status(404).json({ success: false, message: '找不到該筆紀錄' });
        res.json({ success: true });
    } catch (err) {
        console.error('❌ 更新歷史紀錄失敗:', err);
        res.status(500).json({ success: false, message: err.message });
    }
});

router.delete('/:id', async (req, res) => {
    try {
        const userId = await requireUser(req, res, req.query.email);
        if (!userId) return;
        const [result] = await pool.execute(
            'DELETE FROM record_conversations WHERE id = ? AND user_id = ?',
            [req.params.id, userId]
        );
        if (result.affectedRows === 0) return res.status(404).json({ success: false, message: '找不到該筆紀錄' });
        res.json({ success: true });
    } catch (err) {
        console.error('❌ 刪除歷史紀錄失敗:', err);
        res.status(500).json({ success: false, message: err.message });
    }
});

module.exports = router;

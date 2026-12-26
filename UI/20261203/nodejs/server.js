// 引入 dotenv 套件來讀取 .env 檔案
require('dotenv').config();

// 接下來如果要用這個 IP，要透過 process.env 拿出來
const dbHost = process.env.DB_HOST; 

console.log("資料庫連線位置為:", dbHost);

const express = require('express');
const path = require('path');
const app = express();
const pool = require('./database.js');

// 引入認證路由模組
const authRouter = require('./auth.js');
// 歷史紀錄路由（對話清單、訊息、釘選與刪除）
const recordsRouter = require('./public/records.js');

// 1. 讓伺服器能夠解析 JSON 資料（未來前端傳資料給後端用）
app.use(express.json({ limit: '5mb' }));

// 2. 關鍵！指定 public 資料夾為靜態網頁目錄
app.use(express.static(path.join(__dirname, 'public')));

// 3. 掛載認證模組 (包含註冊、登入、忘記密碼收發驗證碼)
// 對應路徑：/api/auth/register, /api/auth/login, /api/auth/send-reset-code, /api/auth/reset-password
app.use('/api/auth', authRouter);
// 歷史紀錄頁面與翻譯頁共用同一組資料庫 API
app.use('/api/records', recordsRouter);

// API 1：模擬 AI 辨識成功，將翻譯文字「存入」資料庫
app.post('/api/logs', async (req, res) => {
    try {
        const { user_id, translated_text } = req.body;
        
        // 執行 SQL 插入指令
        const sql = 'INSERT INTO translation_logs (user_id, translated_text) VALUES (?, ?)';
        const [result] = await pool.execute(sql, [user_id || null, translated_text]);
        
        res.json({ 
            success: true, 
            message: "紀錄儲存成功！", 
            logId: result.insertId 
        });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// API 2：前端網頁用來「讀取」歷史翻譯紀錄
app.get('/api/logs', async (req, res) => {
    try {
        // 執行 SQL 查詢指令，按時間由新到舊排序
        const [rows] = await pool.execute('SELECT * FROM translation_logs ORDER BY created_at DESC');
        res.json({ success: true, data: rows });
    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// 暫存最新辨識到的單字（未來進階可以用 Socket.io 瞬間推給網頁）
let latestWord = "";

// 讓 Python 把即時單字丟進來的通道
app.post('/api/live-word', (req, res) => {
    const { word } = req.body;
    latestWord = word;
    console.log(`📡 收到 AI 傳來的即時單字: ${word}`);
    res.json({ success: true });
});

// 前端網頁用來定時詢問（Polling）有沒有新單字的通道
app.get('/api/live-word', (req, res) => {
    res.json({ word: latestWord });
    // 讀取完就清空，避免重複拿到
    latestWord = ""; 
});

// 前端閒置監控：只輸出到 Node.js 終端機，不寫入資料庫。
app.post('/api/idle-status', (req, res) => {
    const idleMinute = Number(req.body?.idleMinute);
    const remainingMinutes = Number(req.body?.remainingMinutes);

    if (!Number.isFinite(idleMinute) || !Number.isFinite(remainingMinutes)) {
        return res.status(400).json({ success: false, message: '閒置時間格式錯誤' });
    }

    console.log(
        `[閒置監控] 已閒置 ${idleMinute} 分鐘，` +
        `距離自動返回首頁剩餘 ${remainingMinutes} 分鐘`
    );
    return res.json({ success: true });
});

// 4. 設定一個簡單的測試 API 路由
app.get('/api/test', (req, res) => {
    res.json({ message: "後端伺服器運作正常！" });
});

// 5. 啟動伺服器，監聽 Port 3000
const PORT = 3000;
app.listen(PORT, () => {
    console.log(`伺服器已成功啟動！請瀏覽：http://localhost:${PORT}`);
});

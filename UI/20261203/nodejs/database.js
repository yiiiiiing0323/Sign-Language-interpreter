const mysql = require('mysql2/promise');
require('dotenv').config();


// 建立資料庫連線池
// const pool = mysql.createPool({
//     host: process.env.DB_HOST,
//     user: process.env.DB_USER,
//     password: process.env.DB_PASSWORD,
//     database: process.env.DB_NAME,
//     waitForConnections: true,
//     connectionLimit: 5
// });

const pool = mysql.createPool({
    host: '127.0.0.1',
    user: 'root',
    password: '',
    database: 'sign_language',
    waitForConnections: true,
    connectionLimit: 5
});

// 測試連線是否成功
pool.getConnection()
    .then(conn => {
        console.log(" 成功連線到 MySQL 資料庫！");
        conn.release(); // 釋放連線
    })
    .catch(err => {
        console.error("❌ 資料庫連線失敗，請檢查 .env 設定：", err.message);
    });


module.exports = pool;
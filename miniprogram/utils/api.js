/**
 * 微信小程序 API 工具函数
 * 封装与后端 Agent API 的通信
 */

const app = getApp();

const api = {
  /**
   * 发送对话请求
   */
  chat(message, sessionId) {
    return new Promise((resolve, reject) => {
      wx.request({
        url: app.globalData.apiBase + '/api/chat',
        method: 'POST',
        header: { 'Content-Type': 'application/json' },
        data: {
          message: message,
          session_id: sessionId,
          include_quote_detail: true
        },
        success: (res) => {
          if (res.statusCode === 200) {
            resolve(res.data);
          } else {
            reject(new Error('服务器返回错误: ' + res.statusCode));
          }
        },
        fail: (err) => reject(err)
      });
    });
  },

  /**
   * 独立报价计算
   */
  calculateQuote(params) {
    return new Promise((resolve, reject) => {
      wx.request({
        url: app.globalData.apiBase + '/api/quote',
        method: 'POST',
        header: { 'Content-Type': 'application/json' },
        data: params,
        success: (res) => {
          if (res.statusCode === 200) {
            resolve(res.data);
          } else {
            reject(new Error('报价计算出错'));
          }
        },
        fail: (err) => reject(err)
      });
    });
  },

  /**
   * 获取支持的意图类型
   */
  getIntents() {
    return new Promise((resolve, reject) => {
      wx.request({
        url: app.globalData.apiBase + '/api/intents',
        method: 'GET',
        success: (res) => {
          if (res.statusCode === 200) {
            resolve(res.data);
          }
        },
        fail: (err) => reject(err)
      });
    });
  },

  /**
   * 健康检查（是否在线）
   */
  healthCheck() {
    return new Promise((resolve, reject) => {
      wx.request({
        url: app.globalData.apiBase + '/api/health',
        method: 'GET',
        success: (res) => {
          resolve(res.data);
        },
        fail: (err) => reject(err)
      });
    });
  }
};

module.exports = api;

App({
  globalData: {
    // ★ 部署后替换为你的服务器地址
    apiBase: 'https://your-domain.com',
    sessionId: '',
    openid: ''
  },

  onLaunch() {
    // 生成 sessionId
    this.globalData.sessionId = 'wx_' + Date.now() + '_' + Math.random().toString(36).substr(2, 8);

    // 微信登录获取 openid（需要在后端对接微信登录接口）
    // this.wxLogin();
  },

  wxLogin() {
    wx.login({
      success: (res) => {
        if (res.code) {
          wx.request({
            url: this.globalData.apiBase + '/api/wx/login',
            data: { code: res.code },
            success: (resp) => {
              this.globalData.openid = resp.data.openid;
            }
          });
        }
      }
    });
  }
});

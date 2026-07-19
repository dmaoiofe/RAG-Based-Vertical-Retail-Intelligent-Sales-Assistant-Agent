// 聊天页面 JS
const app = getApp();

Page({
  data: {
    messageList: [
      {
        role: 'agent',
        content: '欢迎光临温馨墙布！🎉\n\n我是您的专属导购 张姐，咱们店在本地做了15年，街坊邻居都爱来。\n\n👉 材质区别、环保、施工、预算——只要您问，我都能帮您！\n👉 告诉我房间面积，还能立刻帮您算报价～',
        intentLabel: '开场问候',
        quote: null
      }
    ],
    inputValue: '',
    isLoading: false,
    scrollToView: ''
  },

  onLoad() {
    // 页面加载
  },

  // ── 输入处理 ──
  onInput(e) {
    this.setData({ inputValue: e.detail.value });
  },

  // ── 快捷发送 ──
  sendQuick(e) {
    const msg = e.currentTarget.dataset.msg;
    this.setData({ inputValue: msg });
    this.sendMessage();
  },

  // ── 发送消息 ──
  sendMessage() {
    const msg = this.data.inputValue.trim();
    if (!msg || this.data.isLoading) return;

    // 添加用户消息
    const userMsg = { role: 'user', content: msg };
    const newList = [...this.data.messageList, userMsg];

    this.setData({
      messageList: newList,
      inputValue: '',
      isLoading: true,
      scrollToView: 'msg-' + (newList.length - 1)
    });

    // 调用后端 API
    wx.request({
      url: app.globalData.apiBase + '/api/chat',
      method: 'POST',
      header: { 'Content-Type': 'application/json' },
      data: {
        message: msg,
        session_id: app.globalData.sessionId
      },
      success: (res) => {
        const data = res.data;

        let replyText = data.reply || '抱歉亲，系统出了点小问题，您加微信直接找我聊吧！';

        // 分离报价明细
        const detailIdx = replyText.indexOf('【报价明细】');
        if (detailIdx > 0) {
          replyText = replyText.substring(0, detailIdx).trim();
        }

        const agentMsg = {
          role: 'agent',
          content: replyText,
          intentLabel: data.intent_label || '',
          quote: data.quote || null
        };

        const finalList = [...this.data.messageList, agentMsg];
        this.setData({
          messageList: finalList,
          isLoading: false,
          scrollToView: 'msg-' + (finalList.length - 1)
        });
      },
      fail: () => {
        const errorMsg = {
          role: 'agent',
          content: '哎呀亲，网络不太稳定，您再说一遍呗？或者直接加咱们微信聊！',
          intentLabel: '系统提示',
          quote: null
        };
        const finalList = [...this.data.messageList, errorMsg];
        this.setData({
          messageList: finalList,
          isLoading: false,
          scrollToView: 'msg-' + (finalList.length - 1)
        });
      }
    });
  }
});

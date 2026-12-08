using System;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Shapes;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class AiPolishConfigPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly Border _disableCard;
        private readonly Border _enableCard;
        private readonly Border _disableRing;
        private readonly Border _enableRing;
        private readonly Ellipse _disableDot;
        private readonly Ellipse _enableDot;
        private readonly StackPanel _configPanel;

        private readonly TextBox _urlBox;
        private readonly TextBox _keyBox;
        private readonly TextBox _modelBox;
        private readonly ComboBox _effortCombo;
        private readonly Button _testBtn;
        private readonly TextBlock _testStatusText;

        private readonly TextBox _maxCtxBox;
        private readonly TextBox _maxTokensBox;
        private readonly TextBox _tempBox;
        private readonly TextBox _topPBox;
        private readonly TextBox _presPenBox;
        private readonly TextBox _freqPenBox;
        private readonly TextBox _timeoutBox;

        private SetupState _state;
        private IWizardHost _host;
        private bool _enabled = false;
        private bool _isTesting = false;

        private static readonly string[] EffortValues = { "auto", "none", "minimal", "low", "medium", "high" };

        public string StepTitle { get { return "AI 润色"; } }
        public string PageTitle { get { return "AI 提示词润色配置"; } }
        public string PageSubtitle { get { return "可选配置 OpenAI 兼容接口，在 WebUI 展开提示词编辑器中一键润色提示词"; } }
        public string NextButtonText { get { return _enabled ? "下一步" : "跳过并继续"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return !_isTesting; } }
        public bool IsBusy { get { return _isTesting; } }
        public UIElement View { get { return _root; } }

        public AiPolishConfigPage()
        {
            _root = new StackPanel();

            _disableCard = BuildModeCard(
                "不启用 AI 提示词润色",
                "暂不配置外部 OpenAI 兼容接口，直接继续安装",
                true,
                "默认",
                out _disableRing,
                out _disableDot,
                "不启用说明",
                "• 不配置外部大模型接口，跳过后续“润色提示词”配置页面。\n" +
                "• WebUI 提示词编辑窗口将不显示“AI 润色”按钮。\n" +
                "• 安装完成后可随时编辑 config.ini 的 [ai_polish] 节启用。",
                () => SelectEnabled(false));
            _root.Children.Add(_disableCard);

            _enableCard = BuildModeCard(
                "启用 AI 提示词润色",
                "配置 OpenAI 兼容接口，在 WebUI 展开提示词编辑器右上角一键润色",
                false,
                "",
                out _enableRing,
                out _enableDot,
                "AI 润色说明",
                "• 支持 OpenAI、DeepSeek、Ollama、vLLM、LM Studio 等 OpenAI 兼容接口。\n" +
                "• 启用后将显示下方连接配置与测试按钮，并在下一步进入“润色提示词”页面。\n" +
                "• 所有模型回复均执行严格的思维链（CoT）过滤。",
                () => SelectEnabled(true));
            _root.Children.Add(_enableCard);

            // Collapsible configuration panel (visible only when enabled)
            _configPanel = new StackPanel { Visibility = Visibility.Collapsed };

            // Card 1: API Connection
            StackPanel apiCard = new StackPanel();
            TextBlock h1 = FluentTheme.CreateText("OpenAI 兼容接口设置", 13.5, true);
            h1.Margin = new Thickness(0, 0, 0, 10);
            apiCard.Children.Add(h1);

            // URL row
            Grid urlRow = CreateFormRow("API URL",
                "支持基地址或完整地址：\n" +
                "• https://api.openai.com/v1\n" +
                "• http://127.0.0.1:11434/v1 (Ollama)\n" +
                "• http://127.0.0.1:8000/v1/chat/completions");
            _urlBox = new TextBox { Text = "" };
            _urlBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            _urlBox.ToolTip = "示例: https://api.openai.com/v1 或 http://127.0.0.1:11434/v1";
            Grid.SetColumn(_urlBox, 1);
            urlRow.Children.Add(_urlBox);
            apiCard.Children.Add(urlRow);

            // Key row
            Grid keyRow = CreateFormRow("API Key",
                "填写接口鉴权密钥。若使用无需鉴权的本地服务（如 Ollama / vLLM / LM Studio），可留空；留空时不发送 Authorization 请求头。");
            _keyBox = new TextBox { Text = "" };
            _keyBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            Grid.SetColumn(_keyBox, 1);
            keyRow.Children.Add(_keyBox);
            apiCard.Children.Add(keyRow);

            // Model + Reasoning Effort row
            Grid modelRow = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(130) });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(14) });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(76) });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(180) });

            TextBlock mLbl = FluentTheme.CreateText("模型 ID", 12.5, true);
            mLbl.VerticalAlignment = VerticalAlignment.Center;
            modelRow.Children.Add(mLbl);

            _modelBox = new TextBox { Text = "" };
            _modelBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            _modelBox.ToolTip = "示例: gpt-4o-mini、deepseek-chat、qwen3.5-27b";
            Grid.SetColumn(_modelBox, 1);
            modelRow.Children.Add(_modelBox);

            TextBlock eLbl = FluentTheme.CreateText("思考等级", 12.5, true);
            eLbl.VerticalAlignment = VerticalAlignment.Center;
            Grid.SetColumn(eLbl, 3);
            modelRow.Children.Add(eLbl);

            _effortCombo = new ComboBox();
            _effortCombo.SetResourceReference(FrameworkElement.StyleProperty, "FluentComboBoxStyle");
            _effortCombo.Items.Add("auto（默认，不传参数）");
            _effortCombo.Items.Add("none（关闭思考）");
            _effortCombo.Items.Add("minimal");
            _effortCombo.Items.Add("low");
            _effortCombo.Items.Add("medium");
            _effortCombo.Items.Add("high");
            _effortCombo.SelectedIndex = 0;
            Grid.SetColumn(_effortCombo, 4);
            modelRow.Children.Add(_effortCombo);
            apiCard.Children.Add(modelRow);

            // Test button row
            Grid testRow = new Grid { Margin = new Thickness(0, 2, 0, 0) };
            testRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            testRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            _testBtn = new Button { Content = "测试连接", MinWidth = 104, Margin = new Thickness(0, 0, 12, 0) };
            _testBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _testBtn.Click += (s, e) => RunConnectionTest();
            testRow.Children.Add(_testBtn);

            _testStatusText = FluentTheme.CreateText("点击“测试连接”验证接口、模型与思维链过滤是否正常", 12, false, "TextSecondaryBrush");
            _testStatusText.VerticalAlignment = VerticalAlignment.Center;
            _testStatusText.TextWrapping = TextWrapping.Wrap;
            Grid.SetColumn(_testStatusText, 1);
            testRow.Children.Add(_testStatusText);
            apiCard.Children.Add(testRow);

            _configPanel.Children.Add(FluentTheme.CreateCard(apiCard));

            // Card 2: Collapsible Advanced Parameters
            StackPanel advBody = new StackPanel { Margin = new Thickness(0, 10, 0, 0) };

            Grid row1 = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            row1.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row1.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(14) });
            row1.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row1.Children.Add(CreateCompactField("上下文长度 (0=不限)", out _maxCtxBox, "8192"));
            Grid fMaxTok = CreateCompactField("最大输出 Token", out _maxTokensBox, "2048");
            Grid.SetColumn(fMaxTok, 2);
            row1.Children.Add(fMaxTok);
            advBody.Children.Add(row1);

            Grid row2 = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            row2.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row2.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(14) });
            row2.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row2.Children.Add(CreateCompactField("采样温度 (Temperature)", out _tempBox, "0.7"));
            Grid fTopP = CreateCompactField("Top-P (0-1)", out _topPBox, "0.95");
            Grid.SetColumn(fTopP, 2);
            row2.Children.Add(fTopP);
            advBody.Children.Add(row2);

            Grid row3 = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(14) });
            row3.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row3.Children.Add(CreateCompactField("Presence Penalty", out _presPenBox, "0"));
            Grid fFreq = CreateCompactField("Frequency Penalty", out _freqPenBox, "0");
            Grid.SetColumn(fFreq, 2);
            row3.Children.Add(fFreq);
            advBody.Children.Add(row3);

            Grid row4 = new Grid();
            row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(14) });
            row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row4.Children.Add(CreateCompactField("请求超时 (秒, 5-600)", out _timeoutBox, "120"));
            advBody.Children.Add(row4);

            Expander advExpander = new Expander
            {
                Header = FluentTheme.CreateText("高级上下文与采样参数（可选，[ai_polish]）", 13, true),
                IsExpanded = false,
                Content = advBody
            };
            advExpander.SetResourceReference(Expander.ForegroundProperty, "TextPrimaryBrush");
            _configPanel.Children.Add(FluentTheme.CreateCard(advExpander, new Thickness(16, 12, 16, 12), new Thickness(0, 0, 0, 10)));

            _root.Children.Add(_configPanel);
        }

        private static Border BuildModeCard(
            string title,
            string desc,
            bool showBadge,
            string badgeText,
            out Border ring,
            out Ellipse dot,
            string helpTitle,
            string helpBody,
            Action onClick)
        {
            Grid outer = new Grid();
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            outer.Children.Add(FluentTheme.CreateRadioDot(out ring, out dot));

            StackPanel sp = new StackPanel();
            Grid.SetColumn(sp, 1);

            Grid head = new Grid { Margin = new Thickness(0, 0, 0, 4) };
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            head.Children.Add(FluentTheme.CreateText(title, 14.5, true));
            Grid helpBtn = FluentTheme.CreateHelpButton(helpTitle, helpBody);
            Grid.SetColumn(helpBtn, 1);
            head.Children.Add(helpBtn);

            if (showBadge && !string.IsNullOrEmpty(badgeText))
            {
                Border badge = FluentTheme.CreateBadge(badgeText, "InfoBrush", "InfoBgBrush");
                badge.HorizontalAlignment = HorizontalAlignment.Right;
                Grid.SetColumn(badge, 2);
                head.Children.Add(badge);
            }
            sp.Children.Add(head);

            sp.Children.Add(FluentTheme.CreateText(desc, 12.5, false, "TextSecondaryBrush"));
            outer.Children.Add(sp);

            Border card = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(2),
                Padding = new Thickness(18, 14, 18, 14),
                Margin = new Thickness(0, 0, 0, 12),
                Cursor = Cursors.Hand,
                Child = outer
            };
            FluentTheme.AttachSafeCardClick(card, null, onClick);
            return card;
        }

        private static void ApplyCardVisual(Border card, Border ring, Ellipse dot, bool selected)
        {
            card.SetResourceReference(Border.BackgroundProperty, selected ? "AccentTintBrush" : "CardSurfaceBrush");
            card.SetResourceReference(Border.BorderBrushProperty, selected ? "AccentBrush" : "CardBorderBrush");
            ring.SetResourceReference(Border.BorderBrushProperty, selected ? "AccentBrush" : "ControlBottomBorderBrush");
            dot.Visibility = selected ? Visibility.Visible : Visibility.Collapsed;
        }

        private void SelectEnabled(bool enabled)
        {
            _enabled = enabled;
            _configPanel.Visibility = enabled ? Visibility.Visible : Visibility.Collapsed;
            UpdateVisuals();
            if (_state != null && _state.AiPolishEnabled != enabled)
            {
                _state.AiPolishEnabled = enabled;
                if (_host != null) _host.OnWorkflowModeChanged();
            }
            else if (_host != null)
            {
                _host.RefreshNavButtons();
            }
        }

        private void UpdateVisuals()
        {
            ApplyCardVisual(_disableCard, _disableRing, _disableDot, !_enabled);
            ApplyCardVisual(_enableCard, _enableRing, _enableDot, _enabled);
        }

        private static Grid CreateFormRow(string label, string helpBody)
        {
            Grid row = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(130) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            StackPanel lblHost = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            lblHost.Children.Add(FluentTheme.CreateText(label, 12.5, true));
            if (!string.IsNullOrEmpty(helpBody))
            {
                lblHost.Children.Add(FluentTheme.CreateHelpButton(label, helpBody));
            }
            row.Children.Add(lblHost);
            return row;
        }

        private static Grid CreateCompactField(string label, out TextBox box, string defaultVal)
        {
            Grid g = new Grid();
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(160) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            TextBlock lbl = FluentTheme.CreateText(label, 12, false);
            lbl.VerticalAlignment = VerticalAlignment.Center;
            g.Children.Add(lbl);

            box = new TextBox { Text = defaultVal };
            box.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            Grid.SetColumn(box, 1);
            g.Children.Add(box);
            return g;
        }

        private string SelectedEffortValue()
        {
            int idx = _effortCombo.SelectedIndex;
            if (idx >= 0 && idx < EffortValues.Length) return EffortValues[idx];
            return "auto";
        }

        private bool TryReadAndValidateFields(SetupState target, out string errorMsg)
        {
            errorMsg = "";
            string url = (_urlBox.Text ?? "").Trim();
            string model = (_modelBox.Text ?? "").Trim();
            Uri uri;
            if (string.IsNullOrEmpty(url) ||
                !Uri.TryCreate(url, UriKind.Absolute, out uri) ||
                (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
            {
                errorMsg = "请输入有效的 http:// 或 https:// API URL。";
                return false;
            }
            if (string.IsNullOrEmpty(model))
            {
                errorMsg = "请填写模型 ID（例如 gpt-4o-mini 或 qwen3.5-27b）。";
                return false;
            }

            int maxCtx;
            if (!int.TryParse((_maxCtxBox.Text ?? "").Trim(), out maxCtx) || maxCtx < 0)
            {
                errorMsg = "上下文长度必须为非负整数（0 表示不限制）。";
                return false;
            }
            int maxTok;
            if (!int.TryParse((_maxTokensBox.Text ?? "").Trim(), out maxTok) || maxTok < 1)
            {
                errorMsg = "最大输出 Token 必须为正整数。";
                return false;
            }
            double temp;
            if (!double.TryParse((_tempBox.Text ?? "").Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out temp) || temp < 0.0 || temp > 2.0)
            {
                errorMsg = "采样温度 (Temperature) 必须在 0.0 到 2.0 之间。";
                return false;
            }
            double topP;
            if (!double.TryParse((_topPBox.Text ?? "").Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out topP) || topP <= 0.0 || topP > 1.0)
            {
                errorMsg = "Top-P 必须在 (0.0, 1.0] 之间。";
                return false;
            }
            double presPen;
            if (!double.TryParse((_presPenBox.Text ?? "").Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out presPen) || presPen < -2.0 || presPen > 2.0)
            {
                errorMsg = "Presence Penalty 必须在 -2.0 到 2.0 之间。";
                return false;
            }
            double freqPen;
            if (!double.TryParse((_freqPenBox.Text ?? "").Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out freqPen) || freqPen < -2.0 || freqPen > 2.0)
            {
                errorMsg = "Frequency Penalty 必须在 -2.0 到 2.0 之间。";
                return false;
            }
            int timeoutSec;
            if (!int.TryParse((_timeoutBox.Text ?? "").Trim(), out timeoutSec) || timeoutSec < 5 || timeoutSec > 600)
            {
                errorMsg = "请求超时必须在 5 到 600 秒之间。";
                return false;
            }

            target.AiPolishApiUrl = url;
            target.AiPolishApiKey = (_keyBox.Text ?? "").Trim();
            target.AiPolishModel = model;
            target.AiPolishReasoningEffort = SelectedEffortValue();
            target.AiPolishMaxContextTokens = maxCtx;
            target.AiPolishMaxTokens = maxTok;
            target.AiPolishTemperature = temp;
            target.AiPolishTopP = topP;
            target.AiPolishPresencePenalty = presPen;
            target.AiPolishFrequencyPenalty = freqPen;
            target.AiPolishTimeoutSec = timeoutSec;
            return true;
        }

        private void RunConnectionTest()
        {
            if (_isTesting) return;
            SetupState tempState = new SetupState();
            string errMsg;
            if (!TryReadAndValidateFields(tempState, out errMsg))
            {
                _testStatusText.Text = errMsg;
                _testStatusText.SetResourceReference(TextBlock.ForegroundProperty, "ErrorBrush");
                return;
            }

            tempState.AiPolishEnabled = true;
            CmossConfig cfg = tempState.BuildCmossConfig();

            _isTesting = true;
            _testBtn.IsEnabled = false;
            _testStatusText.Text = "正在发送测试请求...";
            _testStatusText.SetResourceReference(TextBlock.ForegroundProperty, "InfoBrush");
            if (_host != null) _host.RefreshNavButtons();

            Task.Run(() => OpenAiPolishTester.TestConnection(cfg)).ContinueWith(t =>
            {
                _root.Dispatcher.Invoke(() =>
                {
                    _isTesting = false;
                    _testBtn.IsEnabled = true;
                    if (t.IsFaulted || t.Result == null)
                    {
                        _testStatusText.Text = "测试异常: " + (t.Exception != null ? t.Exception.GetBaseException().Message : "未知错误");
                        _testStatusText.SetResourceReference(TextBlock.ForegroundProperty, "ErrorBrush");
                    }
                    else if (t.Result.Success)
                    {
                        _testStatusText.Text = t.Result.Message;
                        _testStatusText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
                    }
                    else
                    {
                        _testStatusText.Text = t.Result.Message;
                        _testStatusText.SetResourceReference(TextBlock.ForegroundProperty, "ErrorBrush");
                    }
                    if (_host != null) _host.RefreshNavButtons();
                });
            });
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            _host = host;

            _enabled = state.AiPolishEnabled;
            _configPanel.Visibility = _enabled ? Visibility.Visible : Visibility.Collapsed;
            UpdateVisuals();

            _urlBox.Text = state.AiPolishApiUrl ?? "";
            _keyBox.Text = state.AiPolishApiKey ?? "";
            _modelBox.Text = state.AiPolishModel ?? "";

            string effort = (state.AiPolishReasoningEffort ?? "auto").Trim().ToLowerInvariant();
            int idx = Array.IndexOf(EffortValues, effort);
            _effortCombo.SelectedIndex = idx >= 0 ? idx : 0;

            _maxCtxBox.Text = state.AiPolishMaxContextTokens.ToString(CultureInfo.InvariantCulture);
            _maxTokensBox.Text = state.AiPolishMaxTokens.ToString(CultureInfo.InvariantCulture);
            _tempBox.Text = state.AiPolishTemperature.ToString(CultureInfo.InvariantCulture);
            _topPBox.Text = state.AiPolishTopP.ToString(CultureInfo.InvariantCulture);
            _presPenBox.Text = state.AiPolishPresencePenalty.ToString(CultureInfo.InvariantCulture);
            _freqPenBox.Text = state.AiPolishFrequencyPenalty.ToString(CultureInfo.InvariantCulture);
            _timeoutBox.Text = state.AiPolishTimeoutSec.ToString(CultureInfo.InvariantCulture);
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            if (_isTesting) return false;

            state.AiPolishEnabled = _enabled;

            if (_enabled)
            {
                string errMsg;
                if (!TryReadAndValidateFields(state, out errMsg))
                {
                    MessageBox.Show(errMsg, "AI 润色配置无效", MessageBoxButton.OK, MessageBoxImage.Warning);
                    return false;
                }
            }

            string iniPath = System.IO.Path.Combine(state.InstallDir, "config.ini");
            ConfigIniWriter.Write(iniPath, state.BuildCmossConfig());
            return true;
        }
    }
}

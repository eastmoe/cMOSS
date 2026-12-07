using System;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class InstallingPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly ProgressBar _progressBar;
        private readonly TextBlock _statusText;
        private readonly TextBlock _percentText;
        private readonly TextBox _logBox;
        private readonly Border _resultBanner;
        private readonly TextBlock _resultTitle;
        private readonly TextBlock _resultMsg;
        private readonly Button _retryBtn;

        private bool _isInstalling;
        private SetupState _state;
        private IWizardHost _host;
        private CancellationTokenSource _cts;

        public string StepTitle { get { return (_state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig) ? "升级" : "安装程序"; } }
        public string PageTitle { get { return (_state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig) ? "正在升级 cMOSS" : "正在安装 cMOSS 并生成配置文件"; } }
        public string PageSubtitle { get { return (_state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig) ? "保留现有配置与模型，仅更新程序组件与运行时" : "正在解压程序组件、创建模型与输出目录、配置图片软链接及系统卸载信息"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return !_isInstalling && (_state == null || !_state.CoreInstallSucceeded); } }
        public bool CanGoNext { get { return !_isInstalling && (_state != null && _state.CoreInstallSucceeded); } }
        public bool IsBusy { get { return _isInstalling; } }
        public UIElement View { get { return _root; } }

        public InstallingPage()
        {
            _root = new StackPanel();

            StackPanel progCard = new StackPanel();
            Grid topRow = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _statusText = FluentTheme.CreateText("准备安装...", 13.5, true);
            topRow.Children.Add(_statusText);

            _percentText = FluentTheme.CreateText("0%", 13, true, "AccentBrush");
            Grid.SetColumn(_percentText, 1);
            topRow.Children.Add(_percentText);
            progCard.Children.Add(topRow);

            _progressBar = new ProgressBar { Minimum = 0, Maximum = 100, Value = 0, Margin = new Thickness(0, 0, 0, 6) };
            _progressBar.SetResourceReference(FrameworkElement.StyleProperty, "FluentProgressBarStyle");
            progCard.Children.Add(_progressBar);

            _root.Children.Add(FluentTheme.CreateCard(progCard));

            _resultTitle = FluentTheme.CreateText("", 13.5, true);
            _resultMsg = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            _retryBtn = new Button { Content = "重试安装", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 8, 0, 0), Visibility = Visibility.Collapsed };
            _retryBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _retryBtn.Click += (s, e) => StartInstall();

            StackPanel resSp = new StackPanel();
            resSp.Children.Add(_resultTitle);
            resSp.Children.Add(_resultMsg);
            resSp.Children.Add(_retryBtn);

            _resultBanner = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14, 10, 14, 10),
                Margin = new Thickness(0, 0, 0, 10),
                Visibility = Visibility.Collapsed,
                Child = resSp
            };
            _resultBanner.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            _root.Children.Add(_resultBanner);

            TextBlock logLbl = FluentTheme.CreateText("安装日志", 12.5, true, "TextSecondaryBrush");
            logLbl.Margin = new Thickness(0, 2, 0, 6);
            _root.Children.Add(logLbl);

            _logBox = new TextBox
            {
                IsReadOnly = true,
                Height = 230,
                TextWrapping = TextWrapping.NoWrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
                FontFamily = new System.Windows.Media.FontFamily("Consolas, Microsoft YaHei UI"),
                FontSize = 11.5,
                Padding = new Thickness(10),
                BorderThickness = new Thickness(1)
            };
            _logBox.SetResourceReference(TextBox.BackgroundProperty, "InputFillBrush");
            _logBox.SetResourceReference(TextBox.ForegroundProperty, "TextPrimaryBrush");
            _logBox.SetResourceReference(TextBox.BorderBrushProperty, "CardBorderBrush");
            _root.Children.Add(_logBox);
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            _host = host;
            if (!state.CoreInstallSucceeded && !_isInstalling)
            {
                StartInstall();
            }
            else
            {
                host.RefreshNavButtons();
            }
        }

        private void StartInstall()
        {
            if (_isInstalling || _state == null) return;
            _isInstalling = true;
            _state.CoreInstallSucceeded = false;
            _resultBanner.Visibility = Visibility.Collapsed;
            _retryBtn.Visibility = Visibility.Collapsed;
            _logBox.Clear();
            _progressBar.Value = 0;
            _percentText.Text = "0%";
            _statusText.Text = "正在开始安装...";
            if (_host != null) _host.RefreshNavButtons();

            _cts = new CancellationTokenSource();
            CancellationToken ct = _cts.Token;

            Task.Run(() =>
            {
                return PayloadInstaller.InstallCore(
                    _state,
                    true,
                    ct,
                    (pct, msg) =>
                    {
                        _root.Dispatcher.BeginInvoke(new Action(() =>
                        {
                            _progressBar.Value = pct;
                            _percentText.Text = pct + "%";
                            _statusText.Text = msg;
                        }));
                    },
                    (line) =>
                    {
                        _root.Dispatcher.BeginInvoke(new Action(() =>
                        {
                            _logBox.AppendText(line + "\r\n");
                            _logBox.ScrollToEnd();
                        }));
                    });
            }).ContinueWith(t =>
            {
                _root.Dispatcher.Invoke(() =>
                {
                    _isInstalling = false;
                    if (t.Exception == null)
                    {
                        bool isUpgrade = _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig;
                        _progressBar.Value = 100;
                        _percentText.Text = "100%";
                        _statusText.Text = isUpgrade ? "升级完成" : "安装与配置生成完成";
                        _resultBanner.SetResourceReference(Border.BackgroundProperty, "SuccessBgBrush");
                        _resultTitle.Text = isUpgrade ? "程序升级完成" : "程序本体安装完成";
                        _resultMsg.Text = isUpgrade
                            ? "已更新程序组件并保留现有配置、模型与输出目录。请点击“下一步”完成。"
                            : "已生成 config.ini 并在“图片”文件夹创建 cMOSS Outputs 快捷入口。请点击“下一步”配置模型。";
                        _resultBanner.Visibility = Visibility.Visible;
                    }
                    else
                    {
                        _state.CoreInstallSucceeded = false;
                        _statusText.Text = "安装失败";
                        _resultBanner.SetResourceReference(Border.BackgroundProperty, "ErrorBgBrush");
                        _resultTitle.Text = "安装过程中出现错误";
                        _resultMsg.Text = t.Exception.GetBaseException().Message;
                        _retryBtn.Visibility = Visibility.Visible;
                        _resultBanner.Visibility = Visibility.Visible;
                    }
                    if (_host != null) _host.RefreshNavButtons();
                });
            });
        }

        public void CancelIfRunning()
        {
            if (_cts != null)
            {
                try { _cts.Cancel(); } catch { }
            }
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            return !_isInstalling && state.CoreInstallSucceeded;
        }
    }
}

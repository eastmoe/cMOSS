using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class NetworkConfigPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly TextBox _portBox;
        private readonly TextBlock _portStatusText;
        private readonly RadioButton _hostLocalRadio;
        private readonly RadioButton _hostLanRadio;
        private readonly CheckBox _autoOpenToggle;
        private readonly CheckBox _autoStartToggle;
        private readonly CheckBox _keepDitToggle;
        private readonly CheckBox _ramUniqueToggle;
        private readonly CheckBox _teaCacheToggle;
        private readonly TextBox _vramBudgetBox;

        public string StepTitle { get { return "网络服务"; } }
        public string PageTitle { get { return "网络服务与启动配置"; } }
        public string PageSubtitle { get { return "配置 cMOSS 内置 HTTP 服务端口、局域网访问权限与自动开启选项"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public NetworkConfigPage()
        {
            _root = new StackPanel();

            // Port & Host card
            StackPanel netCard = new StackPanel();
            TextBlock h1 = FluentTheme.CreateText("WebUI 服务监听设置", 13.5, true);
            h1.Margin = new Thickness(0, 0, 0, 10);
            netCard.Children.Add(h1);

            Grid portRow = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            portRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(130) });
            portRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(140) });
            portRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            portRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            TextBlock pLbl = FluentTheme.CreateText("监听端口 (1-65535)", 12.5, true);
            pLbl.VerticalAlignment = VerticalAlignment.Center;
            portRow.Children.Add(pLbl);

            _portBox = new TextBox { Text = "8189" };
            _portBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            Grid.SetColumn(_portBox, 1);
            portRow.Children.Add(_portBox);

            Button testBtn = new Button { Content = "检测端口可用性", Margin = new Thickness(8, 0, 10, 0) };
            testBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            testBtn.Click += (s, e) => CheckPort();
            Grid.SetColumn(testBtn, 2);
            portRow.Children.Add(testBtn);

            _portStatusText = FluentTheme.CreateText("", 12, false, "TextSecondaryBrush");
            _portStatusText.VerticalAlignment = VerticalAlignment.Center;
            Grid.SetColumn(_portStatusText, 3);
            portRow.Children.Add(_portStatusText);
            netCard.Children.Add(portRow);

            TextBlock hostLbl = FluentTheme.CreateText("监听地址", 12.5, true);
            hostLbl.Margin = new Thickness(0, 6, 0, 6);
            netCard.Children.Add(hostLbl);

            _hostLocalRadio = new RadioButton
            {
                Content = "仅本机访问 (127.0.0.1) — 推荐，更安全",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 4)
            };
            _hostLocalRadio.SetResourceReference(RadioButton.ForegroundProperty, "TextPrimaryBrush");
            _hostLanRadio = new RadioButton
            {
                Content = "允许局域网访问 (0.0.0.0) — 其他设备可通过局域网 IP 访问 WebUI"
            };
            _hostLanRadio.SetResourceReference(RadioButton.ForegroundProperty, "TextPrimaryBrush");
            netCard.Children.Add(_hostLocalRadio);
            netCard.Children.Add(_hostLanRadio);

            _root.Children.Add(FluentTheme.CreateCard(netCard));

            // Auto open & auto start card
            StackPanel autoCard = new StackPanel();
            StackPanel h2Row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 10) };
            h2Row.Children.Add(FluentTheme.CreateText("自动开启服务选项", 13.5, true));
            h2Row.Children.Add(FluentTheme.CreateHelpButton("自动开启选项说明",
                "• 自动打开浏览器: 对应 config.ini 中的 auto_open 选项。\n" +
                "• 开机自动开启服务: 写入 HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run，登录后后台启动服务。"));
            autoCard.Children.Add(h2Row);

            _autoOpenToggle = new CheckBox
            {
                Content = "启动 cMOSS 时自动打开默认浏览器进入 WebUI",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 10)
            };
            _autoOpenToggle.SetResourceReference(FrameworkElement.StyleProperty, "FluentToggleSwitchStyle");
            autoCard.Children.Add(_autoOpenToggle);

            _autoStartToggle = new CheckBox
            {
                Content = "Windows 登录时自动后台开启 cMOSS 网络服务",
                IsChecked = false
            };
            _autoStartToggle.SetResourceReference(FrameworkElement.StyleProperty, "FluentToggleSwitchStyle");
            autoCard.Children.Add(_autoStartToggle);

            _root.Children.Add(FluentTheme.CreateCard(autoCard));

            // Memory card (collapsed Expander for cleaner layout)
            StackPanel memBody = new StackPanel { Margin = new Thickness(0, 10, 0, 0) };
            _keepDitToggle = new CheckBox
            {
                Content = "空闲时保留 DiT 权重在显存中以加速连续出图 (keep_dit_on_gpu)",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 8)
            };
            _keepDitToggle.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            memBody.Children.Add(_keepDitToggle);

            StackPanel ramUniqueRow = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Margin = new Thickness(0, 0, 0, 8)
            };
            _ramUniqueToggle = new CheckBox
            {
                Content = "启用单份权重驻留以节约系统内存 (ram_unique)",
                IsChecked = false,
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = "开启后模型权重按需映射读取，关闭整份权重的进程 RAM 缓存，可显著降低系统内存占用（默认关闭）。"
            };
            _ramUniqueToggle.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            ramUniqueRow.Children.Add(_ramUniqueToggle);
            ramUniqueRow.Children.Add(FluentTheme.CreateHelpButton(
                "单份权重驻留 (ram_unique) 说明",
                "开启后，服务端按需映射模型文件，关闭整份权重的进程 RAM 缓存，可大幅降低系统内存占用；适合小内存环境（默认关闭）。"));
            memBody.Children.Add(ramUniqueRow);

            _teaCacheToggle = new CheckBox
            {
                Content = "启用 TeaCache 加速采样",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 8),
                ToolTip = "在相邻采样步之间复用 DiT 残差。会占用少量显存，生成细节可能变化。"
            };
            _teaCacheToggle.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            memBody.Children.Add(_teaCacheToggle);

            Grid vramRow = new Grid();
            vramRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(220) });
            vramRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(100) });
            vramRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            TextBlock vLbl = FluentTheme.CreateText("推理显存预算 (GiB, 0 = 自动)", 12.5, false);
            vLbl.VerticalAlignment = VerticalAlignment.Center;
            vramRow.Children.Add(vLbl);

            _vramBudgetBox = new TextBox { Text = "0" };
            _vramBudgetBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            Grid.SetColumn(_vramBudgetBox, 1);
            vramRow.Children.Add(_vramBudgetBox);

            TextBlock vHint = FluentTheme.CreateText(" 8 GiB 显卡建议保持 0（自动分配）", 12, false, "TextTertiaryBrush");
            vHint.VerticalAlignment = VerticalAlignment.Center;
            Grid.SetColumn(vHint, 2);
            vramRow.Children.Add(vHint);
            memBody.Children.Add(vramRow);

            Expander memExpander = new Expander
            {
                Header = FluentTheme.CreateText("高级显存设置（可选，[memory]）", 13, true),
                IsExpanded = false,
                Content = memBody
            };
            memExpander.SetResourceReference(Expander.ForegroundProperty, "TextPrimaryBrush");

            _root.Children.Add(FluentTheme.CreateCard(memExpander, new Thickness(16, 12, 16, 12), new Thickness(0, 0, 0, 10)));
        }

        private void CheckPort()
        {
            int port;
            if (!int.TryParse((_portBox.Text ?? "").Trim(), out port) || port < 1 || port > 65535)
            {
                _portStatusText.Text = "端口无效 (需 1-65535)";
                _portStatusText.SetResourceReference(TextBlock.ForegroundProperty, "ErrorBrush");
                return;
            }

            try
            {
                TcpListener listener = new TcpListener(IPAddress.Loopback, port);
                listener.Start();
                listener.Stop();
                _portStatusText.Text = string.Format("端口 {0} 可用", port);
                _portStatusText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
            }
            catch
            {
                _portStatusText.Text = string.Format("端口 {0} 已被占用", port);
                _portStatusText.SetResourceReference(TextBlock.ForegroundProperty, "WarningBrush");
            }
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _portBox.Text = state.Port.ToString();
            _hostLocalRadio.IsChecked = state.Host != "0.0.0.0";
            _hostLanRadio.IsChecked = state.Host == "0.0.0.0";
            _autoOpenToggle.IsChecked = state.AutoOpenBrowser;
            _autoStartToggle.IsChecked = state.AutoStartOnBoot;
            _keepDitToggle.IsChecked = state.KeepDitOnGpu;
            _ramUniqueToggle.IsChecked = state.RamUnique;
            _teaCacheToggle.IsChecked = state.TeaCache;
            _vramBudgetBox.Text = state.VramBudgetGb.ToString(System.Globalization.CultureInfo.InvariantCulture);
            CheckPort();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            int port;
            if (!int.TryParse((_portBox.Text ?? "").Trim(), out port) || port < 1 || port > 65535)
            {
                MessageBox.Show("请输入 1 到 65535 之间的有效端口号。", "端口无效", MessageBoxButton.OK, MessageBoxImage.Warning);
                return false;
            }

            double budget = 0.0;
            double.TryParse((_vramBudgetBox.Text ?? "").Trim(), System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out budget);
            if (budget < 0) budget = 0;

            state.Port = port;
            state.Host = (_hostLanRadio.IsChecked == true) ? "0.0.0.0" : "127.0.0.1";
            state.AutoOpenBrowser = _autoOpenToggle.IsChecked == true;
            state.AutoStartOnBoot = _autoStartToggle.IsChecked == true;
            state.KeepDitOnGpu = _keepDitToggle.IsChecked == true;
            state.RamUnique = _ramUniqueToggle.IsChecked == true;
            state.TeaCache = _teaCacheToggle.IsChecked == true;
            state.VramBudgetGb = budget;

            string iniPath = Path.Combine(state.InstallDir, "config.ini");
            ConfigIniWriter.Write(iniPath, state.BuildCmossConfig());
            RegistryHelper.SetAutoStart(state.AutoStartOnBoot, state.InstallDir, true);
            if (state.Manifest != null)
            {
                state.Manifest.AutoStartRegistered = state.AutoStartOnBoot;
                state.Manifest.Save(state.InstallDir);
            }
            return true;
        }
    }
}

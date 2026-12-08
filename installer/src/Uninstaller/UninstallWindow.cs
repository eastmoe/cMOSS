using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Uninstaller
{
    internal sealed class UninstallWindow : Window
    {
        private readonly UninstallScanResult _scan;
        private bool _isDark;
        private bool _isRunning;

        private readonly StackPanel _selectPanel;
        private readonly StackPanel _progressPanel;
        private readonly StackPanel _donePanel;

        private CheckBox _progCheck;
        private CheckBox _modelsCheck;
        private CheckBox _imagesCheck;
        private Button _uninstallBtn;
        private Button _cancelBtn;
        private Button _closeBtn;
        private Button _themeBtn;

        private ProgressBar _progressBar;
        private TextBlock _statusText;
        private TextBox _logBox;

        private TextBlock _doneTitle;
        private TextBlock _doneDetails;
        private StackPanel _preservedPanel;

        public UninstallWindow(UninstallScanResult scan)
        {
            _scan = scan;
            _isDark = FluentTheme.IsSystemDarkTheme();

            Title = "cMOSS 卸载程序";
            Width = 660;
            Height = 520;
            MinWidth = 580;
            MinHeight = 460;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            FontFamily = new System.Windows.Media.FontFamily("Microsoft YaHei UI, Segoe UI");

            FluentTheme.ConfigureNativeWin11Window(this);
            FluentTheme.ApplyPalette(Resources, _isDark);
            FluentTheme.EnsureStyles(Resources);

            // Body container
            Border contentLayer = new Border
            {
                CornerRadius = new CornerRadius(10, 10, 0, 0),
                BorderThickness = new Thickness(1, 1, 1, 0),
                Margin = new Thickness(12, 8, 12, 0),
                Padding = new Thickness(24, 20, 24, 18)
            };
            contentLayer.SetResourceReference(Border.BackgroundProperty, "LayerSurfaceBrush");
            contentLayer.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");

            Grid bodyGrid = new Grid();
            bodyGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            bodyGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            ScrollViewer sv = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
            StackPanel stages = new StackPanel();
            _selectPanel = BuildSelectPanel();
            _progressPanel = BuildProgressPanel();
            _donePanel = BuildDonePanel();
            _progressPanel.Visibility = Visibility.Collapsed;
            _donePanel.Visibility = Visibility.Collapsed;
            stages.Children.Add(_selectPanel);
            stages.Children.Add(_progressPanel);
            stages.Children.Add(_donePanel);
            sv.Content = stages;
            bodyGrid.Children.Add(sv);

            // Footer
            Border footerBorder = new Border
            {
                BorderThickness = new Thickness(0, 1, 0, 0),
                Padding = new Thickness(0, 14, 0, 0),
                Margin = new Thickness(0, 10, 0, 0)
            };
            footerBorder.SetResourceReference(Border.BorderBrushProperty, "DividerBrush");
            Grid.SetRow(footerBorder, 1);

            Grid footer = new Grid();
            footer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            footer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            footer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            footer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _themeBtn = new Button
            {
                Content = _isDark ? "\u2600" : "\u263E",
                ToolTip = "切换浅色/深色主题",
                Width = 34,
                Height = 32,
                Padding = new Thickness(0)
            };
            _themeBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            _themeBtn.Click += (s, e) => ToggleTheme();
            footer.Children.Add(_themeBtn);

            _cancelBtn = new Button { Content = "取消", MinWidth = 88, Margin = new Thickness(0, 0, 8, 0) };
            _cancelBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _cancelBtn.Click += (s, e) => Close();
            Grid.SetColumn(_cancelBtn, 2);
            footer.Children.Add(_cancelBtn);

            _uninstallBtn = new Button { Content = "开始卸载", MinWidth = 108 };
            _uninstallBtn.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _uninstallBtn.Click += (s, e) => StartUninstall();
            Grid.SetColumn(_uninstallBtn, 3);
            footer.Children.Add(_uninstallBtn);

            _closeBtn = new Button { Content = "完成", MinWidth = 100, Visibility = Visibility.Collapsed };
            _closeBtn.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _closeBtn.Click += (s, e) => Close();
            Grid.SetColumn(_closeBtn, 3);
            footer.Children.Add(_closeBtn);

            footerBorder.Child = footer;
            bodyGrid.Children.Add(footerBorder);
            contentLayer.Child = bodyGrid;
            Content = contentLayer;

            SourceInitialized += (s, e) => FluentTheme.ApplyWin11Backdrop(this, _isDark);
            Closing += (s, e) => { if (_isRunning) e.Cancel = true; };
        }

        private void ToggleTheme()
        {
            _isDark = !_isDark;
            _themeBtn.Content = _isDark ? "\u2600" : "\u263E";
            FluentTheme.ApplyWin11Backdrop(this, _isDark);
        }

        private StackPanel BuildSelectPanel()
        {
            StackPanel sp = new StackPanel();
            TextBlock title = FluentTheme.CreateText("选择要删除的项目", 20, true);
            title.Margin = new Thickness(0, 0, 0, 4);
            sp.Children.Add(title);

            string sub = string.Format("安装目录: {0}  (v{1} {2})",
                string.IsNullOrEmpty(_scan.InstallDir) ? "未检测到" : _scan.InstallDir,
                string.IsNullOrEmpty(_scan.Version) ? "0.0.11" : _scan.Version,
                _scan.Backend ?? "");
            TextBlock subTb = FluentTheme.CreateText(sub, 12.5, false, "TextSecondaryBrush");
            subTb.Margin = new Thickness(0, 0, 0, 14);
            sp.Children.Add(subTb);

            _progCheck = CreateOptionCard(
                sp,
                "程序本体与系统配置",
                "删除 cmoss.exe、GPU 运行时 DLL、config.ini、桌面/开始菜单快捷方式、图片软链接并清理注册表。",
                FluentTheme.FormatBytes(_scan.ProgramSizeBytes),
                true);

            _modelsCheck = CreateOptionCard(
                sp,
                "下载的模型文件",
                string.Format("目录: {0} ({1} 个文件，仅删除安装目录内模型，不影响外部 ComfyUI 模型)", _scan.ModelsDir, _scan.ModelsFileCount),
                FluentTheme.FormatBytes(_scan.ModelsSizeBytes),
                false);

            _imagesCheck = CreateOptionCard(
                sp,
                "生成的图片输出",
                string.Format("目录: {0} ({1} 个文件)", _scan.OutputDir, _scan.ImagesFileCount),
                FluentTheme.FormatBytes(_scan.ImagesSizeBytes),
                false);

            sp.Children.Add(FluentTheme.CreateInfoBar(
                "安全提示",
                "“图片\\cMOSS Outputs”软链接会在卸载程序时安全移除，不会误删未勾选的生成图片。",
                "info"));

            return sp;
        }

        private CheckBox CreateOptionCard(StackPanel parent, string title, string desc, string sizeText, bool defaultChecked)
        {
            Grid g = new Grid();
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            CheckBox chk = new CheckBox
            {
                Content = title,
                IsChecked = defaultChecked,
                FontWeight = FontWeights.SemiBold,
                FontSize = 13.5
            };
            chk.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            chk.Checked += (s, e) => RefreshUninstallButton();
            chk.Unchecked += (s, e) => RefreshUninstallButton();

            StackPanel left = new StackPanel();
            left.Children.Add(chk);
            TextBlock d = FluentTheme.CreateText(desc, 12, false, "TextSecondaryBrush");
            d.Margin = new Thickness(27, 4, 8, 0);
            left.Children.Add(d);
            g.Children.Add(left);

            Border badge = FluentTheme.CreateBadge(sizeText, "InfoBrush", "InfoBgBrush");
            Grid.SetColumn(badge, 1);
            g.Children.Add(badge);

            parent.Children.Add(FluentTheme.CreateCard(g, new Thickness(14, 12, 14, 12), new Thickness(0, 0, 0, 10)));
            return chk;
        }

        private StackPanel BuildProgressPanel()
        {
            StackPanel sp = new StackPanel();
            TextBlock title = FluentTheme.CreateText("正在卸载 cMOSS...", 20, true);
            title.Margin = new Thickness(0, 0, 0, 12);
            sp.Children.Add(title);

            _statusText = FluentTheme.CreateText("准备卸载...", 13, true);
            _statusText.Margin = new Thickness(0, 0, 0, 8);
            sp.Children.Add(_statusText);

            _progressBar = new ProgressBar { Minimum = 0, Maximum = 100, Value = 0, Margin = new Thickness(0, 0, 0, 14) };
            _progressBar.SetResourceReference(FrameworkElement.StyleProperty, "FluentProgressBarStyle");
            sp.Children.Add(_progressBar);

            _logBox = new TextBox
            {
                IsReadOnly = true,
                Height = 250,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                FontFamily = new System.Windows.Media.FontFamily("Consolas, Microsoft YaHei UI"),
                FontSize = 11.5,
                Padding = new Thickness(10),
                BorderThickness = new Thickness(1)
            };
            _logBox.SetResourceReference(TextBox.BackgroundProperty, "InputFillBrush");
            _logBox.SetResourceReference(TextBox.ForegroundProperty, "TextPrimaryBrush");
            _logBox.SetResourceReference(TextBox.BorderBrushProperty, "CardBorderBrush");
            sp.Children.Add(_logBox);

            return sp;
        }

        private StackPanel BuildDonePanel()
        {
            StackPanel sp = new StackPanel();
            _doneTitle = FluentTheme.CreateText("卸载完成", 20, true);
            _doneTitle.Margin = new Thickness(0, 0, 0, 8);
            sp.Children.Add(_doneTitle);

            _doneDetails = FluentTheme.CreateText("", 13, false, "TextSecondaryBrush");
            _doneDetails.Margin = new Thickness(0, 0, 0, 14);
            sp.Children.Add(_doneDetails);

            _preservedPanel = new StackPanel();
            sp.Children.Add(_preservedPanel);
            return sp;
        }

        private void RefreshUninstallButton()
        {
            if (_uninstallBtn == null) return;
            _uninstallBtn.IsEnabled = (_progCheck.IsChecked == true || _modelsCheck.IsChecked == true || _imagesCheck.IsChecked == true);
        }

        private void StartUninstall()
        {
            if (_isRunning) return;
            UninstallOptions opt = new UninstallOptions
            {
                RemoveProgram = _progCheck.IsChecked == true,
                RemoveModels = _modelsCheck.IsChecked == true,
                RemoveImages = _imagesCheck.IsChecked == true
            };

            _isRunning = true;
            _selectPanel.Visibility = Visibility.Collapsed;
            _progressPanel.Visibility = Visibility.Visible;
            _uninstallBtn.IsEnabled = false;
            _cancelBtn.IsEnabled = false;

            Task.Run(() => UninstallEngine.Execute(
                _scan,
                opt,
                (pct, msg) =>
                {
                    Dispatcher.BeginInvoke(new Action(() =>
                    {
                        _progressBar.Value = pct;
                        _statusText.Text = msg;
                    }));
                },
                (line) =>
                {
                    Dispatcher.BeginInvoke(new Action(() =>
                    {
                        _logBox.AppendText(line + "\r\n");
                        _logBox.ScrollToEnd();
                    }));
                })).ContinueWith(t =>
            {
                Dispatcher.Invoke(() =>
                {
                    _isRunning = false;
                    _progressPanel.Visibility = Visibility.Collapsed;
                    _donePanel.Visibility = Visibility.Visible;
                    _uninstallBtn.Visibility = Visibility.Collapsed;
                    _cancelBtn.Visibility = Visibility.Collapsed;
                    _closeBtn.Visibility = Visibility.Visible;

                    UninstallExecutionReport rep = t.Result;
                    if (rep != null && rep.Success)
                    {
                        _doneTitle.Text = "cMOSS 已完成卸载";
                        _doneDetails.Text = opt.RemoveProgram
                            ? "所选项目已删除，Windows 注册表与快捷方式已清理完成。"
                            : "所选数据项目已删除，程序本体保留。";

                        _preservedPanel.Children.Clear();
                        if (rep.PreservedPaths.Count > 0)
                        {
                            StackPanel card = new StackPanel();
                            TextBlock h = FluentTheme.CreateText("已为您保留以下文件夹：", 13, true);
                            h.Margin = new Thickness(0, 0, 0, 6);
                            card.Children.Add(h);
                            foreach (string p in rep.PreservedPaths)
                            {
                                card.Children.Add(FluentTheme.CreateText("• " + p, 12.5, false, "TextSecondaryBrush"));
                            }
                            _preservedPanel.Children.Add(FluentTheme.CreateCard(card));
                        }
                    }
                    else
                    {
                        _doneTitle.Text = "卸载过程中出现问题";
                        _doneDetails.Text = rep != null ? rep.ErrorMessage : "未知错误";
                    }
                });
            });
        }

        public void VerifyViewsForTest()
        {
            FluentTheme.ApplyPalette(Resources, false);
            FluentTheme.ApplyPalette(Resources, true);
            _selectPanel.Visibility = Visibility.Visible;
            _progressPanel.Visibility = Visibility.Visible;
            _donePanel.Visibility = Visibility.Visible;
        }
    }
}

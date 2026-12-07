using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class InstallDirPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly TextBox _dirBox;
        private readonly TextBlock _spaceText;
        private readonly Border _errorBanner;
        private readonly TextBlock _errorText;
        private string _dirHelpText = "";
        private IWizardHost _host;
        private bool _pathValid = true;

        public string StepTitle { get { return "安装目录"; } }
        public string PageTitle { get { return "选择安装位置"; } }
        public string PageSubtitle { get { return "默认安装至当前用户目录，无需管理员权限"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return _pathValid; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public InstallDirPage()
        {
            _root = new StackPanel();

            StackPanel dirCard = new StackPanel();
            StackPanel lblRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
            lblRow.Children.Add(FluentTheme.CreateText("安装目标文件夹", 13.5, true));
            lblRow.Children.Add(FluentTheme.CreateHelpButton("目录结构与快捷链接", () => _dirHelpText));
            dirCard.Children.Add(lblRow);

            Grid row = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _dirBox = new TextBox();
            _dirBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            _dirBox.TextChanged += (s, e) => ValidateAndRefresh();
            row.Children.Add(_dirBox);

            Button browseBtn = new Button { Content = "浏览...", Margin = new Thickness(8, 0, 0, 0) };
            browseBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            browseBtn.Click += (s, e) =>
            {
                IntPtr hwnd = _host != null ? _host.WindowHandle : IntPtr.Zero;
                string picked = NativeMethods.PickFolder(hwnd, "选择 cMOSS 安装目录", _dirBox.Text);
                if (!string.IsNullOrEmpty(picked))
                {
                    if (!picked.EndsWith("\\cMOSS", StringComparison.OrdinalIgnoreCase))
                    {
                        picked = Path.Combine(picked, "cMOSS");
                    }
                    _dirBox.Text = picked;
                }
            };
            Grid.SetColumn(browseBtn, 1);
            row.Children.Add(browseBtn);

            Button resetBtn = new Button { Content = "恢复默认", Margin = new Thickness(8, 0, 0, 0) };
            resetBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            resetBtn.Click += (s, e) => _dirBox.Text = SetupState.GetDefaultInstallDir();
            Grid.SetColumn(resetBtn, 2);
            row.Children.Add(resetBtn);

            dirCard.Children.Add(row);

            _spaceText = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            dirCard.Children.Add(_spaceText);

            _root.Children.Add(FluentTheme.CreateCard(dirCard));

            _errorText = FluentTheme.CreateText("", 12.5, false, "ErrorBrush");
            _errorBanner = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14, 10, 14, 10),
                Margin = new Thickness(0, 0, 0, 10),
                Visibility = Visibility.Collapsed,
                Child = _errorText
            };
            _errorBanner.SetResourceReference(Border.BackgroundProperty, "ErrorBgBrush");
            _errorBanner.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            _root.Children.Add(_errorBanner);
        }

        private void ValidateAndRefresh()
        {
            string raw = (_dirBox.Text ?? "").Trim();
            _pathValid = false;
            _errorBanner.Visibility = Visibility.Collapsed;

            if (string.IsNullOrEmpty(raw))
            {
                _errorText.Text = "请输入有效的安装目录路径。";
                _errorBanner.Visibility = Visibility.Visible;
            }
            else
            {
                try
                {
                    string full = Path.GetFullPath(raw);
                    string root = Path.GetPathRoot(full);
                    ulong freeBytes, totalBytes, totalFree;
                    if (!string.IsNullOrEmpty(root) && NativeMethods.GetDiskFreeSpaceExW(root, out freeBytes, out totalBytes, out totalFree))
                    {
                        _spaceText.Text = string.Format("目标驱动器 ({0}) 可用空间: {1}", root, FluentTheme.FormatBytes(freeBytes));
                        if (freeBytes < 200UL * 1024UL * 1024UL)
                        {
                            _errorText.Text = "目标磁盘可用空间不足 200 MB，请更换磁盘或清理空间。";
                            _errorBanner.Visibility = Visibility.Visible;
                        }
                        else
                        {
                            _pathValid = true;
                        }
                    }
                    else
                    {
                        _spaceText.Text = "无法读取目标驱动器空间信息，请确认盘符存在。";
                        _errorText.Text = "目标路径所在驱动器不可用: " + root;
                        _errorBanner.Visibility = Visibility.Visible;
                    }

                    string picDir = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures);
                    _dirHelpText = string.Format(
                        "• 程序本体与配置: {0}\\cmoss.exe, config.ini, Uninstall.exe\n" +
                        "• 默认模型目录: {0}\\models\\ (未选择外部 LoRA 或自动下载时存放于此)\n" +
                        "• 生成图片目录: {0}\\outputs\\\n" +
                        "• 图片库软链接: {1}\\cMOSS Outputs  ->  {0}\\outputs\\",
                        full.TrimEnd('\\'), picDir);
                }
                catch (Exception ex)
                {
                    _errorText.Text = "路径格式无效: " + ex.Message;
                    _errorBanner.Visibility = Visibility.Visible;
                }
            }

            if (_host != null) _host.RefreshNavButtons();
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _host = host;
            if (string.IsNullOrEmpty(_dirBox.Text))
            {
                _dirBox.Text = state.InstallDir;
            }
            ValidateAndRefresh();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            ValidateAndRefresh();
            if (!_pathValid) return false;
            state.InstallDir = Path.GetFullPath(_dirBox.Text.Trim());
            return true;
        }
    }
}

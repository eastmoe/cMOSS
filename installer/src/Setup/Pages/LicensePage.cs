using System;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class LicensePage : IWizardPage
    {
        private readonly Grid _root;
        private readonly TextBox _licenseBox;
        private readonly CheckBox _acceptCheck;
        private readonly Button _tabMain;
        private readonly Button _tabThird;
        private IWizardHost _host;

        private readonly string _mainLicense;
        private readonly string _thirdPartyLicense;

        public string StepTitle { get { return "许可协议"; } }
        public string PageTitle { get { return "软件许可协议"; } }
        public string PageSubtitle { get { return "请仔细阅读以下开源许可协议条款，同意后方可继续安装"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return _acceptCheck.IsChecked == true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public LicensePage()
        {
            _mainLicense = SetupState.ReadEmbeddedText("LICENSE", "Apache License 2.0");
            string cutlass = SetupState.ReadEmbeddedText("license_cutlass.txt", "");
            string rocblas = SetupState.ReadEmbeddedText("license_rocblas.txt", "");
            string qwen35 = SetupState.ReadEmbeddedText("license_qwen35.txt", "");
            _thirdPartyLicense =
                "=== NVIDIA CUTLASS ===\r\n" + cutlass +
                "\r\n\r\n=== AMD rocBLAS ===\r\n" + rocblas +
                "\r\n\r\n=== Qwen3.5 Tokenizer ===\r\n" + qwen35;

            _root = new Grid();
            _root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(290) });
            _root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            StackPanel tabs = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
            _tabMain = new Button { Content = "cMOSS 主协议 (Apache 2.0)", Margin = new Thickness(0, 0, 8, 0) };
            _tabMain.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _tabThird = new Button { Content = "第三方组件许可" };
            _tabThird.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _tabMain.Click += (s, e) => ShowMain();
            _tabThird.Click += (s, e) => ShowThird();
            tabs.Children.Add(_tabMain);
            tabs.Children.Add(_tabThird);
            _root.Children.Add(tabs);

            _licenseBox = new TextBox
            {
                IsReadOnly = true,
                TextWrapping = TextWrapping.Wrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                FontFamily = new System.Windows.Media.FontFamily("Consolas, Microsoft YaHei UI"),
                FontSize = 12,
                Padding = new Thickness(12),
                BorderThickness = new Thickness(1),
                Text = _mainLicense
            };
            _licenseBox.SetResourceReference(TextBox.BackgroundProperty, "InputFillBrush");
            _licenseBox.SetResourceReference(TextBox.ForegroundProperty, "TextPrimaryBrush");
            _licenseBox.SetResourceReference(TextBox.BorderBrushProperty, "CardBorderBrush");

            Border boxWrap = new Border
            {
                CornerRadius = new CornerRadius(8),
                ClipToBounds = true,
                Child = _licenseBox,
                Margin = new Thickness(0, 0, 0, 14)
            };
            Grid.SetRow(boxWrap, 1);
            _root.Children.Add(boxWrap);

            _acceptCheck = new CheckBox
            {
                Content = "我已阅读并同意上述软件许可协议条款",
                FontWeight = FontWeights.SemiBold
            };
            _acceptCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            _acceptCheck.Checked += (s, e) => { if (_host != null) _host.RefreshNavButtons(); };
            _acceptCheck.Unchecked += (s, e) => { if (_host != null) _host.RefreshNavButtons(); };
            Grid.SetRow(_acceptCheck, 2);
            _root.Children.Add(_acceptCheck);
        }

        private void ShowMain()
        {
            _licenseBox.Text = _mainLicense;
            _tabMain.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _tabThird.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
        }

        private void ShowThird()
        {
            _licenseBox.Text = _thirdPartyLicense;
            _tabMain.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _tabThird.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _host = host;
            _acceptCheck.IsChecked = state.LicenseAccepted;
            host.RefreshNavButtons();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            state.LicenseAccepted = _acceptCheck.IsChecked == true;
            return state.LicenseAccepted;
        }
    }
}

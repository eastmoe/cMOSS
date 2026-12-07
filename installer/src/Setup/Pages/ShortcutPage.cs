using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class ShortcutPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly CheckBox _desktopCheck;
        private readonly CheckBox _startMenuCheck;
        private readonly CheckBox _picturesLinkCheck;
        private string _pathsHelpText = "";

        public string StepTitle { get { return "快捷方式"; } }
        public string PageTitle { get { return "创建桌面与系统快捷方式"; } }
        public string PageSubtitle { get { return "选择要创建的桌面快捷方式、开始菜单入口及图片文件夹软链接"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public ShortcutPage()
        {
            _root = new StackPanel();

            StackPanel card = new StackPanel();
            StackPanel h1Row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 12) };
            h1Row.Children.Add(FluentTheme.CreateText("快捷方式选项", 13.5, true));
            h1Row.Children.Add(FluentTheme.CreateHelpButton("快捷方式目标路径", () => _pathsHelpText));
            card.Children.Add(h1Row);

            _desktopCheck = new CheckBox
            {
                Content = "在桌面创建 cMOSS 快捷方式 (cMOSS.lnk)",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 10)
            };
            _desktopCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            card.Children.Add(_desktopCheck);

            _startMenuCheck = new CheckBox
            {
                Content = "在“开始”菜单创建 cMOSS 与卸载程序快捷方式",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 10)
            };
            _startMenuCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            card.Children.Add(_startMenuCheck);

            _picturesLinkCheck = new CheckBox
            {
                Content = "在“图片”文件夹保留 cMOSS Outputs 软链接 (指向 outputs 目录)",
                IsChecked = true
            };
            _picturesLinkCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            card.Children.Add(_picturesLinkCheck);

            _root.Children.Add(FluentTheme.CreateCard(card));
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _desktopCheck.IsChecked = state.CreateDesktopShortcut;
            _startMenuCheck.IsChecked = state.CreateStartMenuShortcut;
            _picturesLinkCheck.IsChecked = state.CreatePicturesLink;

            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            string startMenu = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "cMOSS");
            string pics = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures);

            _pathsHelpText = string.Format(
                "• 桌面快捷方式: {0}\\cMOSS.lnk\n" +
                "• 开始菜单目录: {1}\\ (cMOSS.lnk, 卸载 cMOSS.lnk)\n" +
                "• 图片目录链接: {2}\\cMOSS Outputs -> {3}\\outputs",
                desktop, startMenu, pics, state.InstallDir);
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            state.CreateDesktopShortcut = _desktopCheck.IsChecked == true;
            state.CreateStartMenuShortcut = _startMenuCheck.IsChecked == true;
            state.CreatePicturesLink = _picturesLinkCheck.IsChecked == true;

            string exePath = Path.Combine(state.InstallDir, "cmoss.exe");
            string iniPath = Path.Combine(state.InstallDir, "config.ini");
            string uninstPath = Path.Combine(state.InstallDir, "Uninstall.exe");
            string iconPath = Path.Combine(state.InstallDir, "cmoss.ico");
            if (!File.Exists(iconPath)) iconPath = exePath;

            string desktopLnk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "cMOSS.lnk");
            string startDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "cMOSS");

            if (state.CreateDesktopShortcut)
            {
                ShortcutHelper.CreateShellShortcut(desktopLnk, exePath, "--config \"" + iniPath + "\"", state.InstallDir, "启动 cMOSS WebUI 服务", iconPath);
            }
            else if (File.Exists(desktopLnk))
            {
                try { File.Delete(desktopLnk); } catch { }
            }

            if (state.CreateStartMenuShortcut)
            {
                ShortcutHelper.CreateShellShortcut(Path.Combine(startDir, "cMOSS.lnk"), exePath, "--config \"" + iniPath + "\"", state.InstallDir, "启动 cMOSS WebUI 服务", iconPath);
                ShortcutHelper.CreateShellShortcut(Path.Combine(startDir, "卸载 cMOSS.lnk"), uninstPath, "", state.InstallDir, "卸载 cMOSS", iconPath);
            }
            else if (Directory.Exists(startDir))
            {
                try { Directory.Delete(startDir, true); } catch { }
            }

            string picLinkPath = "";
            string picLinkType = "";
            if (state.CreatePicturesLink)
            {
                string detail;
                ShortcutHelper.CreatePicturesOutputsLink(Path.Combine(state.InstallDir, "outputs"), out picLinkPath, out picLinkType, out detail);
            }
            else if (state.Manifest != null && !string.IsNullOrEmpty(state.Manifest.PicturesLinkPath))
            {
                ShortcutHelper.RemoveDirectoryLink(state.Manifest.PicturesLinkPath, state.Manifest.PicturesLinkType);
            }

            if (state.Manifest != null)
            {
                state.Manifest.DesktopShortcutPath = state.CreateDesktopShortcut ? desktopLnk : "";
                state.Manifest.StartMenuDir = state.CreateStartMenuShortcut ? startDir : "";
                state.Manifest.PicturesLinkPath = picLinkPath;
                state.Manifest.PicturesLinkType = picLinkType;
                state.Manifest.Save(state.InstallDir);
                RegistryHelper.WriteInstallRegistration(state.Manifest, 1024 * 1024 * 10);
            }

            return true;
        }
    }
}

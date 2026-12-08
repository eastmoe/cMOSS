using System;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class FinishPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly TextBlock _summaryText;
        private readonly Border _successBanner;
        private readonly Border _modelWarnBanner;
        private readonly CheckBox _launchCheck;
        private readonly CheckBox _openDirCheck;
        private SetupState _state;

        public string StepTitle { get { return "完成"; } }
        public string PageTitle { get { return (_state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig) ? "cMOSS 升级完成" : "cMOSS 安装完成"; } }
        public string PageSubtitle { get { return (_state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig) ? "程序已更新至最新版本并保留原有配置" : "所有安装与配置步骤已就绪，您可以立即启动 cMOSS 开始创作"; } }
        public string NextButtonText { get { return "完成"; } }
        public bool CanGoBack { get { return false; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public FinishPage()
        {
            _root = new StackPanel();

            _successBanner = FluentTheme.CreateInfoBar("安装成功", "cMOSS 已成功安装并完成环境配置。", "success");
            _root.Children.Add(_successBanner);

            StackPanel sumCard = new StackPanel();
            TextBlock h = FluentTheme.CreateText("安装摘要", 13.5, true);
            h.Margin = new Thickness(0, 0, 0, 6);
            sumCard.Children.Add(h);
            _summaryText = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            sumCard.Children.Add(_summaryText);
            _root.Children.Add(FluentTheme.CreateCard(sumCard));

            _modelWarnBanner = FluentTheme.CreateInfoBar(
                "尚未检测到完整的必需模型",
                "请先将 DiT、Qwen3.5-9B (TE) 和 FLUX.2 VAE 模型放入配置的模型目录后再启动推理服务。",
                "warning");
            _modelWarnBanner.Visibility = Visibility.Collapsed;
            _root.Children.Add(_modelWarnBanner);

            StackPanel optCard = new StackPanel();
            _launchCheck = new CheckBox
            {
                Content = "立即启动 cMOSS 并打开 WebUI",
                IsChecked = true,
                Margin = new Thickness(0, 0, 0, 8)
            };
            _launchCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            optCard.Children.Add(_launchCheck);

            _openDirCheck = new CheckBox
            {
                Content = "打开安装目录",
                IsChecked = false
            };
            _openDirCheck.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
            optCard.Children.Add(_openDirCheck);
            _root.Children.Add(FluentTheme.CreateCard(optCard));
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            string iniPath = Path.Combine(state.InstallDir, "config.ini");
            CmossConfig cfg = File.Exists(iniPath) ? ConfigIniWriter.ReadIfExists(iniPath) : state.BuildCmossConfig();
            int ditCount = ConfigIniWriter.ScanModelCount(cfg.DitDir, ".safetensors", ".gguf");
            int teCount = ConfigIniWriter.ScanModelCount(cfg.TeDir, ".safetensors");
            int vaeCount = ConfigIniWriter.ScanModelCount(cfg.VaeDir, ".safetensors");
            bool modelsReady = ditCount > 0 && teCount > 0 && vaeCount > 0;

            _modelWarnBanner.Visibility = modelsReady ? Visibility.Collapsed : Visibility.Visible;
            _launchCheck.IsChecked = modelsReady;

            string url = string.Format("http://{0}:{1}", cfg.Host == "0.0.0.0" ? "127.0.0.1" : cfg.Host, cfg.Port);
            string picLink = (state.Manifest != null && !string.IsNullOrEmpty(state.Manifest.PicturesLinkPath))
                ? state.Manifest.PicturesLinkPath
                : "未创建";

            string aiStatus = cfg.AiPolishEnabled
                ? string.Format("已启用 ({0})", string.IsNullOrWhiteSpace(cfg.AiPolishModel) ? "未指定模型" : cfg.AiPolishModel)
                : "未启用";

            _summaryText.Text = string.Format(
                "• 安装位置: {0}\n" +
                "• 计算后端: {1}\n" +
                "• 服务地址: {2} (开机自启: {3})\n" +
                "• AI 提示词润色: {4}\n" +
                "• 图片输出软链接: {5}\n" +
                "• 模型状态: DiT ({6}) / TE ({7}) / VAE ({8})",
                state.InstallDir,
                state.SelectedBackend,
                url,
                state.AutoStartOnBoot ? "已启用" : "未启用",
                aiStatus,
                picLink,
                ditCount > 0 ? "就绪" : "缺失",
                teCount > 0 ? "就绪" : "缺失",
                vaeCount > 0 ? "就绪" : "缺失");
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            if (_openDirCheck.IsChecked == true && Directory.Exists(state.InstallDir))
            {
                try { Process.Start("explorer.exe", state.InstallDir); } catch { }
            }

            if (_launchCheck.IsChecked == true)
            {
                string exe = Path.Combine(state.InstallDir, "cmoss.exe");
                string ini = Path.Combine(state.InstallDir, "config.ini");
                if (File.Exists(exe))
                {
                    try
                    {
                        ProcessStartInfo psi = new ProcessStartInfo
                        {
                            FileName = exe,
                            Arguments = "--config \"" + ini + "\"",
                            WorkingDirectory = state.InstallDir,
                            UseShellExecute = true
                        };
                        Process.Start(psi);
                    }
                    catch { }
                }
            }
            return true;
        }
    }
}

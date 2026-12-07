using System;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class EnvCheckPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly StackPanel _contentPanel;
        private readonly Button _recheckBtn;
        private bool _isDetecting;
        private SetupState _state;
        private IWizardHost _host;

        public string StepTitle { get { return "环境检测"; } }
        public string PageTitle { get { return "系统与 GPU 环境检测"; } }
        public string PageSubtitle { get { return "自动检测操作系统、显卡型号、显存容量与驱动版本，为您匹配最佳计算后端"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return !_isDetecting; } }
        public bool IsBusy { get { return _isDetecting; } }
        public UIElement View { get { return _root; } }

        public EnvCheckPage()
        {
            _root = new StackPanel();

            Grid topBar = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            TextBlock hint = FluentTheme.CreateText("检测硬件显卡驱动版本及可用系统内存：", 13, false, "TextSecondaryBrush");
            hint.VerticalAlignment = VerticalAlignment.Center;
            topBar.Children.Add(hint);

            _recheckBtn = new Button { Content = "重新检测" };
            _recheckBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _recheckBtn.Click += (s, e) => RunDetection();
            Grid.SetColumn(_recheckBtn, 1);
            topBar.Children.Add(_recheckBtn);
            _root.Children.Add(topBar);

            _contentPanel = new StackPanel();
            _root.Children.Add(_contentPanel);
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            _host = host;
            if (state.EnvReport == null)
            {
                RunDetection();
            }
            else
            {
                RenderReport(state.EnvReport);
            }
        }

        private void RunDetection()
        {
            if (_isDetecting) return;
            _isDetecting = true;
            _recheckBtn.IsEnabled = false;
            if (_host != null) _host.RefreshNavButtons();

            _contentPanel.Children.Clear();
            _contentPanel.Children.Add(FluentTheme.CreateInfoBar("正在检测硬件环境...", "正在枚举 DXGI 显卡适配器并查询 NVIDIA / AMD 驱动版本，请稍候。", "info"));

            Task.Run(() => GpuDetector.Detect()).ContinueWith(t =>
            {
                _root.Dispatcher.Invoke(() =>
                {
                    _isDetecting = false;
                    _recheckBtn.IsEnabled = true;
                    if (t.Exception == null && t.Result != null)
                    {
                        _state.EnvReport = t.Result;
                        _state.SelectedBackend = t.Result.RecommendedBackend;
                        RenderReport(t.Result);
                    }
                    else
                    {
                        _contentPanel.Children.Clear();
                        _contentPanel.Children.Add(FluentTheme.CreateInfoBar("环境检测异常", t.Exception != null ? t.Exception.GetBaseException().Message : "未知错误", "error"));
                    }
                    if (_host != null) _host.RefreshNavButtons();
                });
            });
        }

        private void RenderReport(EnvironmentReport r)
        {
            _contentPanel.Children.Clear();

            // Recommendation banner
            _contentPanel.Children.Add(FluentTheme.CreateInfoBar(
                r.HasAnyCompatibleGpu ? "环境检测完成" : "未发现兼容 GPU",
                r.RecommendationReason,
                r.HasAnyCompatibleGpu ? "success" : "warning"));

            // System & RAM card
            Grid sysGrid = new Grid();
            sysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            sysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            StackPanel osCol = new StackPanel();
            osCol.Children.Add(FluentTheme.CreateText("操作系统", 11.5, false, "TextTertiaryBrush"));
            osCol.Children.Add(FluentTheme.CreateText(r.OsName + (r.Is64BitOs ? " (x64)" : " (x86)"), 13, true));
            sysGrid.Children.Add(osCol);

            StackPanel ramCol = new StackPanel();
            Grid.SetColumn(ramCol, 1);
            ramCol.Children.Add(FluentTheme.CreateText("系统内存", 11.5, false, "TextTertiaryBrush"));
            ramCol.Children.Add(FluentTheme.CreateText(
                string.Format("总计 {0} / 可用 {1}", FluentTheme.FormatBytes(r.TotalRamBytes), FluentTheme.FormatBytes(r.AvailRamBytes)),
                13, true));
            sysGrid.Children.Add(ramCol);

            _contentPanel.Children.Add(FluentTheme.CreateCard(sysGrid));

            // GPU cards
            if (r.Gpus.Count == 0)
            {
                _contentPanel.Children.Add(FluentTheme.CreateInfoBar("未检测到独立或集成显卡", "DXGI 未返回物理显示适配器。", "warning"));
                return;
            }

            foreach (GpuInfo gpu in r.Gpus)
            {
                StackPanel gpuCard = new StackPanel();
                Grid header = new Grid { Margin = new Thickness(0, 0, 0, 6) };
                header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

                header.Children.Add(FluentTheme.CreateText(gpu.Name, 14, true));

                string badgeText = gpu.IsCompatible ? (gpu.RecommendedBackend + " 就绪") : "暂不支持";
                string fg = gpu.StatusSeverity == "success" ? "SuccessBrush" : "WarningBrush";
                string bg = gpu.StatusSeverity == "success" ? "SuccessBgBrush" : "WarningBgBrush";
                Border badge = FluentTheme.CreateBadge(badgeText, fg, bg);
                Grid.SetColumn(badge, 1);
                header.Children.Add(badge);
                gpuCard.Children.Add(header);

                Grid details = new Grid { Margin = new Thickness(0, 0, 0, 6) };
                details.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                details.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

                StackPanel vramCol = new StackPanel();
                vramCol.Children.Add(FluentTheme.CreateText("专用显存", 11.5, false, "TextTertiaryBrush"));
                vramCol.Children.Add(FluentTheme.CreateText(FluentTheme.FormatBytes(gpu.VramBytes), 12.5, true));
                details.Children.Add(vramCol);

                StackPanel drvCol = new StackPanel();
                Grid.SetColumn(drvCol, 1);
                drvCol.Children.Add(FluentTheme.CreateText("驱动版本", 11.5, false, "TextTertiaryBrush"));
                string drvTxt = gpu.DriverVersion;
                if (!string.IsNullOrEmpty(gpu.CudaDriverVersion))
                {
                    drvTxt += string.Format(" (CUDA {0})", gpu.CudaDriverVersion);
                }
                drvCol.Children.Add(FluentTheme.CreateText(drvTxt, 12.5, true));
                details.Children.Add(drvCol);
                gpuCard.Children.Add(details);

                gpuCard.Children.Add(FluentTheme.CreateText(gpu.CompatibilityNote, 12, false, "TextSecondaryBrush"));
                _contentPanel.Children.Add(FluentTheme.CreateCard(gpuCard));
            }
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            return !_isDetecting;
        }
    }
}

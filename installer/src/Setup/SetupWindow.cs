using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using cMOSS.Installer.Common;
using cMOSS.Installer.Setup.Pages;

namespace cMOSS.Installer.Setup
{
    internal sealed class SetupWindow : Window, IWizardHost
    {
        private readonly SetupState _state;
        private readonly IWizardPage _welcomePage;
        private readonly IWizardPage _installingPage;
        private readonly IWizardPage _modelModePage;
        private readonly IWizardPage _aiPolishConfigPage;
        private readonly IWizardPage _aiPolishPromptPage;
        private readonly IWizardPage _finishPage;
        private readonly List<IWizardPage> _allPages;
        private readonly List<IWizardPage> _activePages = new List<IWizardPage>();
        private readonly StackPanel _sidebar;
        private readonly Border _sidebarBgLayer;
        private readonly List<Border> _navItems = new List<Border>();
        private readonly List<Border> _navIndicators = new List<Border>();
        private readonly List<TextBlock> _navNumbers = new List<TextBlock>();

        private readonly TextBlock _pageTitleText;
        private readonly TextBlock _pageSubtitleText;
        private readonly ScrollViewer _contentScroll;
        private readonly ContentControl _pageHost;
        private readonly Button _cancelBtn;
        private readonly Button _backBtn;
        private readonly Button _nextBtn;
        private readonly Button _themeBtn;

        private int _currentIndex = 0;

        public IntPtr WindowHandle
        {
            get { return new WindowInteropHelper(this).Handle; }
        }

        public SetupWindow(SetupState state)
        {
            _state = state;
            Title = string.Format("cMOSS 安装向导 v{0}", _state.Version);
            Width = 1040;
            Height = 650;
            MinWidth = 900;
            MinHeight = 580;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            FontFamily = new System.Windows.Media.FontFamily("Microsoft YaHei UI, Segoe UI");

            FluentTheme.ConfigureNativeWin11Window(this);
            FluentTheme.ApplyPalette(Resources, _state.IsDarkTheme);
            FluentTheme.EnsureStyles(Resources);

            _welcomePage = new WelcomePage();
            _installingPage = new InstallingPage();
            _modelModePage = new ModelModePage();
            _aiPolishConfigPage = new AiPolishConfigPage();
            _aiPolishPromptPage = new AiPolishPromptPage();
            _finishPage = new FinishPage();

            _allPages = new List<IWizardPage>
            {
                _welcomePage,
                new LicensePage(),
                new EnvCheckPage(),
                new InstallDirPage(),
                new ComponentPage(),
                _installingPage,
                _modelModePage,
                new ModelDetailPage(),
                new NetworkConfigPage(),
                _aiPolishConfigPage,
                _aiPolishPromptPage,
                new ShortcutPage(),
                _finishPage
            };

            // Body: Position-varying illustration sidebar + step rail + Content Layer
            Grid body = new Grid();
            body.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(236) });
            body.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            Grid sidebarHost = new Grid { ClipToBounds = true };

            // Layer 0: Position-varying transparency artwork (2D orthogonal OpacityMask gradients)
            BitmapSource sidebarArt = FluentTheme.LoadImageResource("sidebar_bg.png");
            if (sidebarArt != null)
            {
                ImageBrush artBrush = new ImageBrush(sidebarArt)
                {
                    Stretch = Stretch.Uniform,
                    AlignmentX = AlignmentX.Right,
                    AlignmentY = AlignmentY.Center,
                    Viewbox = new Rect(0.05, 0.00, 0.78, 1.00),
                    ViewboxUnits = BrushMappingMode.RelativeToBoundingBox
                };
                RenderOptions.SetBitmapScalingMode(artBrush, BitmapScalingMode.Fant);

                LinearGradientBrush hMask = new LinearGradientBrush
                {
                    StartPoint = new Point(0, 0),
                    EndPoint = new Point(1, 0)
                };
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x0A, 0xFF, 0xFF, 0xFF), 0.00));
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x26, 0xFF, 0xFF, 0xFF), 0.19));
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xD0, 0xFF, 0xFF, 0xFF), 0.38));
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xFF, 0xFF, 0xFF, 0xFF), 0.64));
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xD8, 0xFF, 0xFF, 0xFF), 0.88));
                hMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x33, 0xFF, 0xFF, 0xFF), 1.00));
                hMask.Freeze();

                Border innerArt = new Border
                {
                    IsHitTestVisible = false,
                    Background = artBrush,
                    OpacityMask = hMask
                };

                LinearGradientBrush vMask = new LinearGradientBrush
                {
                    StartPoint = new Point(0, 0),
                    EndPoint = new Point(0, 1)
                };
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x14, 0xFF, 0xFF, 0xFF), 0.00));
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xD8, 0xFF, 0xFF, 0xFF), 0.13));
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xFF, 0xFF, 0xFF, 0xFF), 0.28));
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0xF0, 0xFF, 0xFF, 0xFF), 0.68));
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x80, 0xFF, 0xFF, 0xFF), 0.88));
                vMask.GradientStops.Add(new GradientStop(Color.FromArgb(0x14, 0xFF, 0xFF, 0xFF), 1.00));
                vMask.Freeze();

                _sidebarBgLayer = new Border
                {
                    ClipToBounds = true,
                    IsHitTestVisible = false,
                    OpacityMask = vMask,
                    Child = innerArt
                };
                UpdateSidebarArtworkTheme();
                sidebarHost.Children.Add(_sidebarBgLayer);
            }

            // Layer 1: Left compact step-number rail
            Grid railGrid = new Grid
            {
                Width = 44,
                HorizontalAlignment = HorizontalAlignment.Left,
                Margin = new Thickness(8, 12, 0, 12)
            };
            railGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            railGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            _sidebar = new StackPanel();
            railGrid.Children.Add(_sidebar);

            _themeBtn = new Button
            {
                Content = _state.IsDarkTheme ? "\u2600" : "\u263E",
                ToolTip = "切换浅色/深色主题",
                Width = 36,
                Height = 32,
                Padding = new Thickness(0),
                HorizontalAlignment = HorizontalAlignment.Center
            };
            _themeBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            _themeBtn.Click += (s, e) => ToggleTheme();
            Grid.SetRow(_themeBtn, 1);
            railGrid.Children.Add(_themeBtn);

            sidebarHost.Children.Add(railGrid);
            body.Children.Add(sidebarHost);

            // Right elevated content card
            Border contentLayer = new Border
            {
                CornerRadius = new CornerRadius(10, 0, 0, 0),
                BorderThickness = new Thickness(1, 1, 0, 0),
                Padding = new Thickness(28, 22, 28, 18)
            };
            contentLayer.SetResourceReference(Border.BackgroundProperty, "LayerSurfaceBrush");
            contentLayer.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            Grid.SetColumn(contentLayer, 1);

            Grid rightGrid = new Grid();
            rightGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            rightGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            rightGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            StackPanel header = new StackPanel { Margin = new Thickness(0, 0, 0, 14) };
            _pageTitleText = FluentTheme.CreateText("", 21, true);
            _pageTitleText.Margin = new Thickness(0, 0, 0, 3);
            header.Children.Add(_pageTitleText);
            _pageSubtitleText = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            header.Children.Add(_pageSubtitleText);
            rightGrid.Children.Add(header);

            _pageHost = new ContentControl { Focusable = false };
            _contentScroll = new ScrollViewer
            {
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
                FocusVisualStyle = null,
                Padding = new Thickness(0, 0, 6, 0),
                Content = _pageHost
            };
            Grid.SetRow(_contentScroll, 1);
            rightGrid.Children.Add(_contentScroll);

            // Footer
            Border footerBorder = new Border
            {
                BorderThickness = new Thickness(0, 1, 0, 0),
                Padding = new Thickness(0, 14, 0, 0),
                Margin = new Thickness(0, 10, 0, 0)
            };
            footerBorder.SetResourceReference(Border.BorderBrushProperty, "DividerBrush");
            Grid.SetRow(footerBorder, 2);

            Grid footerGrid = new Grid();
            footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _cancelBtn = new Button { Content = "取消", MinWidth = 82 };
            _cancelBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            _cancelBtn.Click += (s, e) => Close();
            footerGrid.Children.Add(_cancelBtn);

            _backBtn = new Button { Content = "上一步", MinWidth = 92, Margin = new Thickness(0, 0, 8, 0) };
            _backBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _backBtn.Click += (s, e) => GoBack();
            Grid.SetColumn(_backBtn, 2);
            footerGrid.Children.Add(_backBtn);

            _nextBtn = new Button { Content = "下一步", MinWidth = 104 };
            _nextBtn.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _nextBtn.Click += (s, e) => GoNext();
            Grid.SetColumn(_nextBtn, 3);
            footerGrid.Children.Add(_nextBtn);

            footerBorder.Child = footerGrid;
            rightGrid.Children.Add(footerBorder);
            contentLayer.Child = rightGrid;
            body.Children.Add(contentLayer);

            Content = body;

            SourceInitialized += (s, e) => FluentTheme.ApplyWin11Backdrop(this, _state.IsDarkTheme);
            Closing += OnWindowClosing;

            RebuildActiveWorkflow();
            NavigateTo(0, false);
        }

        private void RebuildActiveWorkflow()
        {
            IWizardPage currentPage = (_currentIndex >= 0 && _currentIndex < _activePages.Count)
                ? _activePages[_currentIndex]
                : null;

            _activePages.Clear();
            if (_state.HasValidExistingInstall && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig)
            {
                // Streamlined 3-step upgrade: Welcome -> Installing -> Finish
                _activePages.Add(_welcomePage);
                _activePages.Add(_installingPage);
                _activePages.Add(_finishPage);
            }
            else
            {
                foreach (IWizardPage p in _allPages)
                {
                    if (p == _aiPolishPromptPage && !_state.AiPolishEnabled)
                    {
                        continue;
                    }
                    _activePages.Add(p);
                }
            }

            if (currentPage != null)
            {
                int newIdx = _activePages.IndexOf(currentPage);
                if (newIdx >= 0) _currentIndex = newIdx;
                else if (_currentIndex >= _activePages.Count) _currentIndex = Math.Max(0, _activePages.Count - 1);
            }

            _sidebar.Children.Clear();
            _navItems.Clear();
            _navIndicators.Clear();
            _navNumbers.Clear();

            for (int i = 0; i < _activePages.Count; i++)
            {
                Grid itemGrid = new Grid();
                itemGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(4) });
                itemGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

                Border indicator = new Border
                {
                    Width = 3,
                    Height = 16,
                    CornerRadius = new CornerRadius(1.5),
                    VerticalAlignment = VerticalAlignment.Center,
                    Visibility = Visibility.Collapsed
                };
                indicator.SetResourceReference(Border.BackgroundProperty, "AccentBrush");
                itemGrid.Children.Add(indicator);
                _navIndicators.Add(indicator);

                TextBlock numTb = new TextBlock
                {
                    Text = (i + 1).ToString(),
                    FontSize = 13,
                    FontWeight = FontWeights.SemiBold,
                    HorizontalAlignment = HorizontalAlignment.Center,
                    VerticalAlignment = VerticalAlignment.Center
                };
                Grid.SetColumn(numTb, 1);
                itemGrid.Children.Add(numTb);
                _navNumbers.Add(numTb);

                Border navPill = new Border
                {
                    CornerRadius = new CornerRadius(6),
                    Height = 30,
                    Margin = new Thickness(0, 0, 0, 3),
                    ToolTip = string.Format("{0}. {1}", i + 1, _activePages[i].StepTitle),
                    Child = itemGrid
                };
                _navItems.Add(navPill);
                _sidebar.Children.Add(navPill);
            }
        }

        public void OnWorkflowModeChanged()
        {
            RebuildActiveWorkflow();
            UpdateSidebar();
            RefreshNavButtons();
        }

        private void UpdateSidebarArtworkTheme()
        {
            if (_sidebarBgLayer != null)
            {
                _sidebarBgLayer.Opacity = _state.IsDarkTheme ? 0.88 : 0.96;
            }
        }

        private void ToggleTheme()
        {
            _state.IsDarkTheme = !_state.IsDarkTheme;
            _themeBtn.Content = _state.IsDarkTheme ? "\u2600" : "\u263E";
            FluentTheme.ApplyWin11Backdrop(this, _state.IsDarkTheme);
            UpdateSidebarArtworkTheme();
        }

        private void OnWindowClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            IWizardPage cur = _activePages[_currentIndex];
            if (_currentIndex == _activePages.Count - 1) return;

            if (cur.IsBusy)
            {
                MessageBoxResult res = MessageBox.Show(
                    "当前正在执行安装或模型下载任务，确定要中止并退出向导吗？",
                    "确认取消",
                    MessageBoxButton.YesNo,
                    MessageBoxImage.Warning);
                if (res != MessageBoxResult.Yes)
                {
                    e.Cancel = true;
                    return;
                }
                InstallingPage ip = cur as InstallingPage;
                if (ip != null) ip.CancelIfRunning();
                ModelDetailPage md = cur as ModelDetailPage;
                if (md != null) md.CancelDownloadIfRunning();
            }
        }

        public void NavigateTo(int index, bool animate)
        {
            if (index < 0 || index >= _activePages.Count) return;
            _currentIndex = index;
            IWizardPage page = _activePages[index];

            _pageHost.Content = page.View;
            _contentScroll.ScrollToTop();

            if (animate)
            {
                DoubleAnimation fade = new DoubleAnimation(0.0, 1.0, TimeSpan.FromMilliseconds(170));
                _pageHost.BeginAnimation(OpacityProperty, fade);
            }

            page.OnEnter(_state, this);
            _pageTitleText.Text = page.PageTitle;
            _pageSubtitleText.Text = page.PageSubtitle;
            UpdateSidebar();
            RefreshNavButtons();
        }

        private void UpdateSidebar()
        {
            for (int i = 0; i < _activePages.Count; i++)
            {
                bool isCurrent = i == _currentIndex;
                bool isDone = i < _currentIndex;

                _navIndicators[i].Visibility = isCurrent ? Visibility.Visible : Visibility.Collapsed;
                if (isCurrent)
                {
                    _navItems[i].SetResourceReference(Border.BackgroundProperty, "AccentTintBrush");
                }
                else
                {
                    _navItems[i].Background = System.Windows.Media.Brushes.Transparent;
                }

                _navNumbers[i].Text = (i + 1).ToString();
                _navNumbers[i].FontWeight = isCurrent ? FontWeights.Bold : FontWeights.SemiBold;
                _navNumbers[i].SetResourceReference(TextBlock.ForegroundProperty,
                    isCurrent ? "AccentBrush" : (isDone ? "SuccessBrush" : "TextSecondaryBrush"));
            }
        }

        public void RefreshNavButtons()
        {
            IWizardPage page = _activePages[_currentIndex];
            _nextBtn.Content = page.NextButtonText;
            _nextBtn.IsEnabled = page.CanGoNext;

            bool allowBack = page.CanGoBack && _currentIndex > 0;
            // Once core install succeeded, don't go back to InstallingPage or earlier
            int modelModeIdx = _activePages.IndexOf(_modelModePage);
            if (_state.CoreInstallSucceeded && modelModeIdx >= 0 && _currentIndex == modelModeIdx)
            {
                allowBack = false;
            }
            _backBtn.IsEnabled = allowBack && !page.IsBusy;
            _backBtn.Visibility = (_currentIndex == 0 || _currentIndex == _activePages.Count - 1) ? Visibility.Collapsed : Visibility.Visible;
            _cancelBtn.Visibility = (_currentIndex == _activePages.Count - 1) ? Visibility.Collapsed : Visibility.Visible;
            _cancelBtn.IsEnabled = !page.IsBusy;
        }

        public void GoNext()
        {
            IWizardPage page = _activePages[_currentIndex];
            if (!page.OnNext(_state, this)) return;

            if (_currentIndex >= _activePages.Count - 1)
            {
                Close();
                return;
            }

            int nextIdx = _currentIndex + 1;
            if (page is ModelModePage && _state.ModelMode == ModelConfigMode.Skip)
            {
                nextIdx = _currentIndex + 2; // Skip ModelDetailPage directly to NetworkConfigPage
            }
            NavigateTo(nextIdx, true);
        }

        public void GoBack()
        {
            if (_currentIndex <= 0) return;
            int modelModeIdx = _activePages.IndexOf(_modelModePage);
            if (_state.CoreInstallSucceeded && modelModeIdx >= 0 && _currentIndex <= modelModeIdx) return;

            IWizardPage page = _activePages[_currentIndex];
            int prevIdx = _currentIndex - 1;
            if (page is NetworkConfigPage && _state.ModelMode == ModelConfigMode.Skip)
            {
                prevIdx = _currentIndex - 2; // Jump back over skipped ModelDetailPage to ModelModePage
            }
            NavigateTo(prevIdx, true);
        }

        public void VerifyAllPagesForTest()
        {
            // Cycle Light/Dark and verify both 3-step UpgradePreserveConfig and 11-step FreshInstall workflows
            FluentTheme.ApplyPalette(Resources, false);
            _state.IsDarkTheme = false;
            UpdateSidebarArtworkTheme();
            FluentTheme.ApplyPalette(Resources, true);
            _state.IsDarkTheme = true;
            UpdateSidebarArtworkTheme();

            // 1) Verify 3-step UpgradePreserveConfig workflow
            _state.HasValidExistingInstall = true;
            _state.WorkflowMode = InstallWorkflowMode.UpgradePreserveConfig;
            RebuildActiveWorkflow();
            for (int i = 0; i < _activePages.Count; i++)
            {
                _currentIndex = i;
                _pageHost.Content = _activePages[i].View;
                if (!(_activePages[i] is InstallingPage))
                {
                    _activePages[i].OnEnter(_state, this);
                }
                _pageTitleText.Text = _activePages[i].PageTitle;
                _pageSubtitleText.Text = _activePages[i].PageSubtitle;
                UpdateSidebar();
                RefreshNavButtons();
            }

            // 2) Verify FreshInstall workflow with AI Polish disabled (12 steps)
            _state.HasValidExistingInstall = false;
            _state.WorkflowMode = InstallWorkflowMode.FreshInstall;
            _state.AiPolishEnabled = false;
            RebuildActiveWorkflow();
            for (int i = 0; i < _activePages.Count; i++)
            {
                _currentIndex = i;
                _pageHost.Content = _activePages[i].View;
                if (!(_activePages[i] is InstallingPage))
                {
                    if (_activePages[i] is ModelDetailPage)
                    {
                        _state.ModelMode = ModelConfigMode.AutoDownload;
                        _activePages[i].OnEnter(_state, this);
                        _state.ModelMode = ModelConfigMode.ManualPaths;
                        _activePages[i].OnEnter(_state, this);
                    }
                    else
                    {
                        _activePages[i].OnEnter(_state, this);
                    }
                }
                _pageTitleText.Text = _activePages[i].PageTitle;
                _pageSubtitleText.Text = _activePages[i].PageSubtitle;
                UpdateSidebar();
                RefreshNavButtons();
            }

            // 3) Verify FreshInstall workflow with AI Polish enabled (13 steps, includes AiPolishPromptPage)
            _state.AiPolishEnabled = true;
            RebuildActiveWorkflow();
            if (!_activePages.Contains(_aiPolishPromptPage))
            {
                throw new InvalidOperationException("AiPolishPromptPage missing when AiPolishEnabled=true");
            }
            foreach (IWizardPage p in new IWizardPage[] { _aiPolishConfigPage, _aiPolishPromptPage })
            {
                _currentIndex = _activePages.IndexOf(p);
                _pageHost.Content = p.View;
                p.OnEnter(_state, this);
                _pageTitleText.Text = p.PageTitle;
                _pageSubtitleText.Text = p.PageSubtitle;
                UpdateSidebar();
                RefreshNavButtons();
            }
        }
    }
}

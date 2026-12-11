using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class AiPolishPromptPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly TextBox _promptBox;
        private readonly TextBlock _charCountText;

        public string StepTitle { get { return "润色提示词"; } }
        public string PageTitle { get { return "润色提示词模板"; } }
        public string PageSubtitle { get { return "配置发送给 AI 模型的润色指令（置于用户输入之前，非系统提示词）"; } }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public AiPolishPromptPage()
        {
            _root = new StackPanel();

            StackPanel card = new StackPanel();

            Grid head = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel titleRow = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            TextBlock h1 = FluentTheme.CreateText("前置润色提示词", 13.5, true);
            h1.VerticalAlignment = VerticalAlignment.Center;
            titleRow.Children.Add(h1);
            titleRow.Children.Add(FluentTheme.CreateHelpButton(
                "润色提示词说明",
                "• 默认模板整合了 MOSS-Image 官方 Prompt Enhancer Skill 规范（包含自然语言 Caption 与紧凑单行 JSON Layout 规则）。\n" +
                "• 画面描述默认统一输出英文，避免长篇中文描述被模型直接当成文字画在画面中；需显示的中文文字仍会保留在双引号或 Layout text 字段内。\n" +
                "• 发送请求时，本提示词将作为单条 user 消息置于用户输入内容之前（非系统提示词）。\n" +
                "• 所有模型回复均会自动执行严格的思维链（CoT）过滤。\n" +
                "• 内容将保存至 config.ini 的 [ai_polish] polish_prompt 配置项。"));
            head.Children.Add(titleRow);

            _charCountText = FluentTheme.CreateText("0 字", 12, false, "TextSecondaryBrush");
            _charCountText.VerticalAlignment = VerticalAlignment.Center;
            _charCountText.Margin = new Thickness(0, 0, 10, 0);
            Grid.SetColumn(_charCountText, 2);
            head.Children.Add(_charCountText);

            Button resetBtn = new Button { Content = "恢复默认提示词" };
            resetBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            resetBtn.Click += (s, e) =>
            {
                _promptBox.Text = AiPolishDefaults.DefaultPrompt;
                UpdateCharCount();
            };
            Grid.SetColumn(resetBtn, 3);
            head.Children.Add(resetBtn);
            card.Children.Add(head);

            _promptBox = new TextBox
            {
                AcceptsReturn = true,
                TextWrapping = TextWrapping.Wrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                VerticalContentAlignment = VerticalAlignment.Top,
                Height = 350,
                Padding = new Thickness(10, 8, 10, 8),
                FontSize = 12.5
            };
            _promptBox.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            _promptBox.TextChanged += (s, e) => UpdateCharCount();
            card.Children.Add(_promptBox);

            _root.Children.Add(FluentTheme.CreateCard(card));
        }

        private void UpdateCharCount()
        {
            int len = (_promptBox.Text ?? "").Length;
            _charCountText.Text = string.Format("{0} 字", len);
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _promptBox.Text = string.IsNullOrWhiteSpace(state.AiPolishPrompt)
                ? AiPolishDefaults.DefaultPrompt
                : state.AiPolishPrompt;
            UpdateCharCount();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            string val = (_promptBox.Text ?? "").Trim();
            if (string.IsNullOrEmpty(val))
            {
                MessageBox.Show("润色提示词不能为空，可点击“恢复默认提示词”。", "提示词为空", MessageBoxButton.OK, MessageBoxImage.Warning);
                return false;
            }
            state.AiPolishPrompt = val;
            string iniPath = Path.Combine(state.InstallDir, "config.ini");
            ConfigIniWriter.Write(iniPath, state.BuildCmossConfig());
            return true;
        }
    }
}

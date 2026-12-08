using System;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Effects;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Microsoft.Win32;

namespace cMOSS.Installer.Common
{
    internal static class FluentTheme
    {
        public static bool IsSystemDarkTheme()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"))
                {
                    if (key != null)
                    {
                        object val = key.GetValue("AppsUseLightTheme");
                        if (val is int)
                        {
                            return ((int)val) == 0;
                        }
                    }
                }
            }
            catch { }
            return false;
        }

        public static Color GetSystemAccentColor(bool isDark)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\DWM"))
                {
                    if (key != null)
                    {
                        object val = key.GetValue("AccentColor");
                        if (val is int)
                        {
                            uint abgr = unchecked((uint)(int)val);
                            byte r = (byte)(abgr & 0xFF);
                            byte g = (byte)((abgr >> 8) & 0xFF);
                            byte b = (byte)((abgr >> 16) & 0xFF);
                            // Ensure sufficient contrast on dark/light surfaces
                            double lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
                            if (isDark && lum < 0.38)
                                return Color.FromRgb(0x60, 0xCD, 0xFF);
                            if (!isDark && lum > 0.72)
                                return Color.FromRgb(0x00, 0x67, 0xC0);
                            return Color.FromRgb(r, g, b);
                        }
                    }
                }
            }
            catch { }
            return isDark ? Color.FromRgb(0x60, 0xCD, 0xFF) : Color.FromRgb(0x00, 0x67, 0xC0);
        }

        private static Color AdjustBrightness(Color c, double factor)
        {
            byte r = (byte)Math.Max(0, Math.Min(255, (int)(c.R * factor)));
            byte g = (byte)Math.Max(0, Math.Min(255, (int)(c.G * factor)));
            byte b = (byte)Math.Max(0, Math.Min(255, (int)(c.B * factor)));
            return Color.FromArgb(c.A, r, g, b);
        }

        public static bool IsWindows11MicaSupported()
        {
            try
            {
                Version v = Environment.OSVersion.Version;
                return v.Major >= 10 && v.Build >= 22621;
            }
            catch
            {
                return false;
            }
        }

        public static void ApplyPalette(ResourceDictionary res, bool isDark)
        {
            Color accent = GetSystemAccentColor(isDark);
            Color accentHover = isDark ? AdjustBrightness(accent, 0.90) : AdjustBrightness(accent, 1.12);
            Color accentPressed = isDark ? AdjustBrightness(accent, 0.78) : AdjustBrightness(accent, 0.85);

            SetBrush(res, "AccentBrush", accent);
            SetBrush(res, "AccentHoverBrush", accentHover);
            SetBrush(res, "AccentPressedBrush", accentPressed);
            SetBrush(res, "AccentTextBrush", isDark ? Color.FromRgb(0x00, 0x00, 0x00) : Color.FromRgb(0xFF, 0xFF, 0xFF));
            SetBrush(res, "AccentTintBrush", Color.FromArgb(isDark ? (byte)0x2A : (byte)0x18, accent.R, accent.G, accent.B));
            SetBrush(res, "AccentLinkBrush", isDark ? Color.FromRgb(0x75, 0xD4, 0xFF) : Color.FromRgb(0x00, 0x5A, 0x9E));

            if (isDark)
            {
                SetBrush(res, "FallbackWindowBrush", Color.FromRgb(0x20, 0x20, 0x20));
                SetBrush(res, "LayerSurfaceBrush", Color.FromArgb(0x88, 0x2C, 0x2C, 0x2C));
                SetBrush(res, "CardSurfaceBrush", Color.FromArgb(0xB8, 0x32, 0x32, 0x32));
                SetBrush(res, "CardHoverBrush", Color.FromArgb(0xCC, 0x3A, 0x3A, 0x3A));
                SetBrush(res, "CardBorderBrush", Color.FromArgb(0x22, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "SubtleHoverBrush", Color.FromArgb(0x16, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "SubtlePressedBrush", Color.FromArgb(0x0E, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "ControlFillBrush", Color.FromArgb(0xCC, 0x38, 0x38, 0x38));
                SetBrush(res, "ControlHoverFillBrush", Color.FromArgb(0xE0, 0x42, 0x42, 0x42));
                SetBrush(res, "ControlBorderBrush", Color.FromArgb(0x28, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "ControlBottomBorderBrush", Color.FromArgb(0x45, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "InputFillBrush", Color.FromArgb(0xCC, 0x26, 0x26, 0x26));
                SetBrush(res, "TextPrimaryBrush", Color.FromRgb(0xFF, 0xFF, 0xFF));
                SetBrush(res, "TextSecondaryBrush", Color.FromRgb(0xCE, 0xCE, 0xCE));
                SetBrush(res, "TextTertiaryBrush", Color.FromRgb(0x96, 0x96, 0x96));
                SetBrush(res, "DividerBrush", Color.FromArgb(0x1E, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "TrackBrush", Color.FromArgb(0x38, 0xFF, 0xFF, 0xFF));

                SetBrush(res, "SuccessBrush", Color.FromRgb(0x6C, 0xCB, 0x5F));
                SetBrush(res, "SuccessBgBrush", Color.FromArgb(0x30, 0x6C, 0xCB, 0x5F));
                SetBrush(res, "WarningBrush", Color.FromRgb(0xFC, 0xE1, 0x00));
                SetBrush(res, "WarningBgBrush", Color.FromArgb(0x28, 0xFC, 0xE1, 0x00));
                SetBrush(res, "ErrorBrush", Color.FromRgb(0xFF, 0x99, 0xA4));
                SetBrush(res, "ErrorBgBrush", Color.FromArgb(0x30, 0xFF, 0x99, 0xA4));
                SetBrush(res, "InfoBrush", Color.FromRgb(0x60, 0xCD, 0xFF));
                SetBrush(res, "InfoBgBrush", Color.FromArgb(0x28, 0x60, 0xCD, 0xFF));
            }
            else
            {
                SetBrush(res, "FallbackWindowBrush", Color.FromRgb(0xF3, 0xF3, 0xF3));
                SetBrush(res, "LayerSurfaceBrush", Color.FromArgb(0xB8, 0xFA, 0xFA, 0xFA));
                SetBrush(res, "CardSurfaceBrush", Color.FromArgb(0xE6, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "CardHoverBrush", Color.FromArgb(0xF5, 0xF9, 0xF9, 0xF9));
                SetBrush(res, "CardBorderBrush", Color.FromArgb(0x14, 0x00, 0x00, 0x00));
                SetBrush(res, "SubtleHoverBrush", Color.FromArgb(0x0D, 0x00, 0x00, 0x00));
                SetBrush(res, "SubtlePressedBrush", Color.FromArgb(0x16, 0x00, 0x00, 0x00));
                SetBrush(res, "ControlFillBrush", Color.FromArgb(0xEE, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "ControlHoverFillBrush", Color.FromArgb(0xFF, 0xF9, 0xF9, 0xF9));
                SetBrush(res, "ControlBorderBrush", Color.FromArgb(0x1A, 0x00, 0x00, 0x00));
                SetBrush(res, "ControlBottomBorderBrush", Color.FromArgb(0x36, 0x00, 0x00, 0x00));
                SetBrush(res, "InputFillBrush", Color.FromArgb(0xFF, 0xFF, 0xFF, 0xFF));
                SetBrush(res, "TextPrimaryBrush", Color.FromRgb(0x1B, 0x1B, 0x1B));
                SetBrush(res, "TextSecondaryBrush", Color.FromRgb(0x5C, 0x5C, 0x5C));
                SetBrush(res, "TextTertiaryBrush", Color.FromRgb(0x76, 0x76, 0x76));
                SetBrush(res, "DividerBrush", Color.FromArgb(0x12, 0x00, 0x00, 0x00));
                SetBrush(res, "TrackBrush", Color.FromArgb(0x24, 0x00, 0x00, 0x00));

                SetBrush(res, "SuccessBrush", Color.FromRgb(0x0F, 0x7B, 0x0F));
                SetBrush(res, "SuccessBgBrush", Color.FromArgb(0x1A, 0x0F, 0x7B, 0x0F));
                SetBrush(res, "WarningBrush", Color.FromRgb(0x9D, 0x5D, 0x00));
                SetBrush(res, "WarningBgBrush", Color.FromArgb(0x1A, 0x9D, 0x5D, 0x00));
                SetBrush(res, "ErrorBrush", Color.FromRgb(0xC4, 0x2B, 0x1C));
                SetBrush(res, "ErrorBgBrush", Color.FromArgb(0x18, 0xC4, 0x2B, 0x1C));
                SetBrush(res, "InfoBrush", Color.FromRgb(0x00, 0x67, 0xC0));
                SetBrush(res, "InfoBgBrush", Color.FromArgb(0x18, 0x00, 0x67, 0xC0));
            }
        }

        private static void SetBrush(ResourceDictionary res, string key, Color c)
        {
            SolidColorBrush b = new SolidColorBrush(c);
            b.Freeze();
            res[key] = b;
        }

        public static void EnsureStyles(ResourceDictionary res)
        {
            if (res.Contains("AccentButtonStyle")) return;

            res["AccentButtonStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='Button'>
  <Setter Property='Background' Value='{DynamicResource AccentBrush}'/>
  <Setter Property='Foreground' Value='{DynamicResource AccentTextBrush}'/>
  <Setter Property='BorderThickness' Value='0'/>
  <Setter Property='Padding' Value='16,7'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='FontWeight' Value='SemiBold'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='SnapsToDevicePixels' Value='True'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='Button'>
        <Border x:Name='Bd' Background='{TemplateBinding Background}' CornerRadius='6' Padding='{TemplateBinding Padding}'>
          <ContentPresenter HorizontalAlignment='Center' VerticalAlignment='Center'/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property='IsMouseOver' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource AccentHoverBrush}'/>
          </Trigger>
          <Trigger Property='IsPressed' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource AccentPressedBrush}'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.42'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["StandardButtonStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='Button'>
  <Setter Property='Background' Value='{DynamicResource ControlFillBrush}'/>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='BorderBrush' Value='{DynamicResource ControlBorderBrush}'/>
  <Setter Property='BorderThickness' Value='1'/>
  <Setter Property='Padding' Value='14,7'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='SnapsToDevicePixels' Value='True'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='Button'>
        <Border x:Name='Bd' Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}'
                BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='6' Padding='{TemplateBinding Padding}'>
          <ContentPresenter HorizontalAlignment='Center' VerticalAlignment='Center'/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property='IsMouseOver' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource ControlHoverFillBrush}'/>
          </Trigger>
          <Trigger Property='IsPressed' Value='True'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.82'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.42'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["SubtleButtonStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='Button'>
  <Setter Property='Background' Value='Transparent'/>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='BorderThickness' Value='0'/>
  <Setter Property='Padding' Value='12,7'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='Button'>
        <Border x:Name='Bd' Background='{TemplateBinding Background}' CornerRadius='6' Padding='{TemplateBinding Padding}'>
          <ContentPresenter HorizontalAlignment='Center' VerticalAlignment='Center'/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property='IsMouseOver' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource SubtleHoverBrush}'/>
          </Trigger>
          <Trigger Property='IsPressed' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource SubtlePressedBrush}'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.4'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["HelpButtonStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='Button'>
  <Setter Property='Background' Value='{DynamicResource SubtleHoverBrush}'/>
  <Setter Property='Foreground' Value='{DynamicResource TextSecondaryBrush}'/>
  <Setter Property='BorderBrush' Value='{DynamicResource CardBorderBrush}'/>
  <Setter Property='BorderThickness' Value='1'/>
  <Setter Property='Width' Value='20'/>
  <Setter Property='Height' Value='20'/>
  <Setter Property='FontSize' Value='11'/>
  <Setter Property='FontWeight' Value='Bold'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='VerticalAlignment' Value='Center'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='Button'>
        <Border x:Name='Bd' Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}'
                BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='10'>
          <ContentPresenter HorizontalAlignment='Center' VerticalAlignment='Center'/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property='IsMouseOver' Value='True'>
            <Setter TargetName='Bd' Property='Background' Value='{DynamicResource AccentTintBrush}'/>
            <Setter Property='Foreground' Value='{DynamicResource AccentBrush}'/>
          </Trigger>
          <Trigger Property='IsPressed' Value='True'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.8'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["FluentTextBoxStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='TextBox'>
  <Setter Property='Background' Value='{DynamicResource InputFillBrush}'/>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='CaretBrush' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='BorderBrush' Value='{DynamicResource ControlBorderBrush}'/>
  <Setter Property='BorderThickness' Value='1'/>
  <Setter Property='Padding' Value='10,7'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='VerticalContentAlignment' Value='Center'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='TextBox'>
        <Grid>
          <Border x:Name='Bd' Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}'
                  BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='6'>
            <ScrollViewer x:Name='PART_ContentHost' Margin='2,0' VerticalAlignment='{TemplateBinding VerticalContentAlignment}'/>
          </Border>
          <Border x:Name='FocusBar' Height='2' VerticalAlignment='Bottom' Margin='4,0,4,0'
                  CornerRadius='1' Background='{DynamicResource AccentBrush}' Visibility='Collapsed'/>
        </Grid>
        <ControlTemplate.Triggers>
          <Trigger Property='IsKeyboardFocused' Value='True'>
            <Setter TargetName='FocusBar' Property='Visibility' Value='Visible'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter TargetName='Bd' Property='Opacity' Value='0.5'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["FluentCheckBoxStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='CheckBox'>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='VerticalContentAlignment' Value='Center'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='CheckBox'>
        <StackPanel Orientation='Horizontal' Background='Transparent'>
          <Border x:Name='Box' Width='18' Height='18' CornerRadius='4' Margin='0,0,9,0'
                  VerticalAlignment='Center' Background='{DynamicResource ControlFillBrush}'
                  BorderBrush='{DynamicResource ControlBottomBorderBrush}' BorderThickness='1.2'>
            <Path x:Name='CheckMark' Data='M 3.5,8.5 L 7,12 L 13.5,4.5'
                  Stroke='{DynamicResource AccentTextBrush}' StrokeThickness='2'
                  StrokeStartLineCap='Round' StrokeEndLineCap='Round' StrokeLineJoin='Round'
                  Visibility='Collapsed'/>
          </Border>
          <ContentPresenter VerticalAlignment='{TemplateBinding VerticalContentAlignment}' RecognizesAccessKey='True'/>
        </StackPanel>
        <ControlTemplate.Triggers>
          <Trigger Property='IsChecked' Value='True'>
            <Setter TargetName='Box' Property='Background' Value='{DynamicResource AccentBrush}'/>
            <Setter TargetName='Box' Property='BorderBrush' Value='{DynamicResource AccentBrush}'/>
            <Setter TargetName='CheckMark' Property='Visibility' Value='Visible'/>
          </Trigger>
          <Trigger Property='IsMouseOver' Value='True'>
            <Setter TargetName='Box' Property='Opacity' Value='0.88'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter Property='Opacity' Value='0.45'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["FluentToggleSwitchStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='CheckBox'>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='CheckBox'>
        <Grid Background='Transparent'>
          <Grid.ColumnDefinitions>
            <ColumnDefinition Width='Auto'/>
            <ColumnDefinition Width='*'/>
          </Grid.ColumnDefinitions>
          <Border x:Name='Pill' Width='42' Height='22' CornerRadius='11'
                  Background='{DynamicResource ControlFillBrush}'
                  BorderBrush='{DynamicResource ControlBottomBorderBrush}' BorderThickness='1.2'
                  VerticalAlignment='Center'>
            <Ellipse x:Name='Knob' Width='14' Height='14' Margin='3,0' HorizontalAlignment='Left'
                     VerticalAlignment='Center' Fill='{DynamicResource TextSecondaryBrush}'/>
          </Border>
          <ContentPresenter Grid.Column='1' Margin='12,0,0,0' VerticalAlignment='Center'/>
        </Grid>
        <ControlTemplate.Triggers>
          <Trigger Property='IsChecked' Value='True'>
            <Setter TargetName='Pill' Property='Background' Value='{DynamicResource AccentBrush}'/>
            <Setter TargetName='Pill' Property='BorderBrush' Value='{DynamicResource AccentBrush}'/>
            <Setter TargetName='Knob' Property='HorizontalAlignment' Value='Right'/>
            <Setter TargetName='Knob' Property='Fill' Value='{DynamicResource AccentTextBrush}'/>
          </Trigger>
          <Trigger Property='IsEnabled' Value='False'>
            <Setter Property='Opacity' Value='0.45'/>
          </Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["FluentProgressBarStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='ProgressBar'>
  <Setter Property='Height' Value='6'/>
  <Setter Property='Foreground' Value='{DynamicResource AccentBrush}'/>
  <Setter Property='Background' Value='{DynamicResource TrackBrush}'/>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='ProgressBar'>
        <Grid x:Name='TemplateRoot'>
          <Border Background='{TemplateBinding Background}' CornerRadius='3'/>
          <Border x:Name='PART_Track' CornerRadius='3' ClipToBounds='True'>
            <Border x:Name='PART_Indicator' HorizontalAlignment='Left' Background='{TemplateBinding Foreground}' CornerRadius='3'/>
          </Border>
        </Grid>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");

            res["FluentComboBoxStyle"] = ParseStyle(@"
<Style xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
       xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'
       TargetType='ComboBox'>
  <Setter Property='Background' Value='{DynamicResource InputFillBrush}'/>
  <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
  <Setter Property='BorderBrush' Value='{DynamicResource ControlBorderBrush}'/>
  <Setter Property='BorderThickness' Value='1'/>
  <Setter Property='Padding' Value='10,6'/>
  <Setter Property='FontSize' Value='13'/>
  <Setter Property='Cursor' Value='Hand'/>
  <Setter Property='SnapsToDevicePixels' Value='True'/>
  <Setter Property='ItemContainerStyle'>
    <Setter.Value>
      <Style TargetType='ComboBoxItem'>
        <Setter Property='Foreground' Value='{DynamicResource TextPrimaryBrush}'/>
        <Setter Property='Background' Value='Transparent'/>
        <Setter Property='Padding' Value='10,6'/>
        <Setter Property='Cursor' Value='Hand'/>
        <Setter Property='Template'>
          <Setter.Value>
            <ControlTemplate TargetType='ComboBoxItem'>
              <Border x:Name='ItemBd' Background='{TemplateBinding Background}' Padding='{TemplateBinding Padding}' CornerRadius='4' Margin='3,1'>
                <ContentPresenter/>
              </Border>
              <ControlTemplate.Triggers>
                <Trigger Property='IsHighlighted' Value='True'>
                  <Setter TargetName='ItemBd' Property='Background' Value='{DynamicResource SubtleHoverBrush}'/>
                </Trigger>
                <Trigger Property='IsSelected' Value='True'>
                  <Setter TargetName='ItemBd' Property='Background' Value='{DynamicResource AccentTintBrush}'/>
                </Trigger>
              </ControlTemplate.Triggers>
            </ControlTemplate>
          </Setter.Value>
        </Setter>
      </Style>
    </Setter.Value>
  </Setter>
  <Setter Property='Template'>
    <Setter.Value>
      <ControlTemplate TargetType='ComboBox'>
        <Grid>
          <ToggleButton x:Name='ToggleButton' Focusable='False'
                        IsChecked='{Binding IsDropDownOpen, Mode=TwoWay, RelativeSource={RelativeSource TemplatedParent}}'
                        ClickMode='Press' Background='{TemplateBinding Background}'
                        BorderBrush='{TemplateBinding BorderBrush}' BorderThickness='{TemplateBinding BorderThickness}'>
            <ToggleButton.Template>
              <ControlTemplate TargetType='ToggleButton'>
                <Border x:Name='Bd' Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}'
                        BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='6'>
                  <Grid>
                    <Grid.ColumnDefinitions>
                      <ColumnDefinition Width='*'/>
                      <ColumnDefinition Width='28'/>
                    </Grid.ColumnDefinitions>
                    <Path Grid.Column='1' Data='M 0,0 L 4.5,4.5 L 9,0' Stroke='{DynamicResource TextSecondaryBrush}'
                          StrokeThickness='1.6' StrokeStartLineCap='Round' StrokeEndLineCap='Round' StrokeLineJoin='Round'
                          HorizontalAlignment='Center' VerticalAlignment='Center'/>
                  </Grid>
                </Border>
                <ControlTemplate.Triggers>
                  <Trigger Property='IsMouseOver' Value='True'>
                    <Setter TargetName='Bd' Property='Background' Value='{DynamicResource ControlHoverFillBrush}'/>
                  </Trigger>
                </ControlTemplate.Triggers>
              </ControlTemplate>
            </ToggleButton.Template>
          </ToggleButton>
          <ContentPresenter IsHitTestVisible='False' Content='{TemplateBinding SelectionBoxItem}'
                            ContentTemplate='{TemplateBinding SelectionBoxItemTemplate}'
                            Margin='10,6,28,6' VerticalAlignment='Center' HorizontalAlignment='Left'/>
          <Popup x:Name='Popup' Placement='Bottom' IsOpen='{TemplateBinding IsDropDownOpen}' AllowsTransparency='True'
                 Focusable='False' PopupAnimation='Slide'>
            <Border MinWidth='{TemplateBinding ActualWidth}' MaxHeight='240' Margin='0,3,0,0'
                    Background='{DynamicResource CardSurfaceBrush}' BorderBrush='{DynamicResource CardBorderBrush}'
                    BorderThickness='1' CornerRadius='6' Padding='0,3'>
              <ScrollViewer SnapsToDevicePixels='True'>
                <StackPanel IsItemsHost='True' KeyboardNavigation.DirectionalNavigation='Contained'/>
              </ScrollViewer>
            </Border>
          </Popup>
        </Grid>
      </ControlTemplate>
    </Setter.Value>
  </Setter>
</Style>");
        }

        private static Style ParseStyle(string xaml)
        {
            return (Style)XamlReader.Parse(xaml);
        }

        public static BitmapSource LoadImageResource(string resourceName)
        {
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                using (Stream s = asm.GetManifestResourceStream(resourceName))
                {
                    if (s == null) return null;
                    MemoryStream ms = new MemoryStream();
                    s.CopyTo(ms);
                    ms.Position = 0;
                    BitmapImage img = new BitmapImage();
                    img.BeginInit();
                    img.StreamSource = ms;
                    img.CacheOption = BitmapCacheOption.OnLoad;
                    img.EndInit();
                    img.Freeze();
                    return img;
                }
            }
            catch
            {
                return null;
            }
        }

        public static void SetWindowIconFromResource(Window win, string resourceName = "cmoss.ico")
        {
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                using (Stream s = asm.GetManifestResourceStream(resourceName))
                {
                    if (s != null)
                    {
                        MemoryStream ms = new MemoryStream();
                        s.CopyTo(ms);
                        ms.Position = 0;
                        win.Icon = BitmapFrame.Create(ms, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad);
                    }
                }
            }
            catch { }
        }

        public static void ConfigureNativeWin11Window(Window win)
        {
            win.WindowStyle = WindowStyle.SingleBorderWindow;
            win.AllowsTransparency = false;
            win.ResizeMode = ResizeMode.CanResize;
            SetWindowIconFromResource(win, "cmoss.ico");
        }

        public static void ApplyWin11Backdrop(Window win, bool isDark)
        {
            ApplyPalette(win.Resources, isDark);
            EnsureStyles(win.Resources);

            bool micaSupported = IsWindows11MicaSupported();
            if (micaSupported)
            {
                win.Background = Brushes.Transparent;
            }
            else
            {
                win.SetResourceReference(Window.BackgroundProperty, "FallbackWindowBrush");
            }

            IntPtr hwnd = new WindowInteropHelper(win).Handle;
            if (hwnd == IntPtr.Zero) return;

            HwndSource src = HwndSource.FromHwnd(hwnd);
            if (src != null && src.CompositionTarget != null && micaSupported)
            {
                src.CompositionTarget.BackgroundColor = Colors.Transparent;
            }

            try
            {
                int darkMode = isDark ? 1 : 0;
                NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_USE_IMMERSIVE_DARK_MODE, ref darkMode, sizeof(int));

                int cornerPref = NativeMethods.DWMWCP_ROUND;
                NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerPref, sizeof(int));

                if (micaSupported)
                {
                    NativeMethods.MARGINS margins = new NativeMethods.MARGINS
                    {
                        cxLeftWidth = -1,
                        cxRightWidth = -1,
                        cyTopHeight = -1,
                        cyBottomHeight = -1
                    };
                    NativeMethods.DwmExtendFrameIntoClientArea(hwnd, ref margins);

                    int backdrop = NativeMethods.DWMSBT_MAINWINDOW;
                    NativeMethods.DwmSetWindowAttribute(hwnd, NativeMethods.DWMWA_SYSTEMBACKDROP_TYPE, ref backdrop, sizeof(int));
                }
            }
            catch { }
        }

        public static UIElement CreateBrandLogo(double size)
        {
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                using (Stream s = asm.GetManifestResourceStream("cmoss.ico"))
                {
                    if (s != null)
                    {
                        MemoryStream ms = new MemoryStream();
                        s.CopyTo(ms);
                        ms.Position = 0;
                        IconBitmapDecoder decoder = new IconBitmapDecoder(
                            ms,
                            BitmapCreateOptions.PreservePixelFormat,
                            BitmapCacheOption.OnLoad);
                        BitmapFrame best = null;
                        foreach (BitmapFrame f in decoder.Frames)
                        {
                            if (best == null || f.PixelWidth > best.PixelWidth)
                            {
                                best = f;
                            }
                        }
                        if (best != null)
                        {
                            best.Freeze();
                            Image img = new Image
                            {
                                Source = best,
                                Width = size,
                                Height = size,
                                Stretch = Stretch.Uniform
                            };
                            RenderOptions.SetBitmapScalingMode(img, BitmapScalingMode.Fant);
                            return img;
                        }
                    }
                }
            }
            catch { }

            Viewbox vb = new Viewbox { Width = size, Height = size };
            Canvas canvas = new Canvas { Width = 64, Height = 64 };

            LinearGradientBrush bg = new LinearGradientBrush();
            bg.MappingMode = BrushMappingMode.Absolute;
            bg.StartPoint = new Point(8, 6);
            bg.EndPoint = new Point(56, 58);
            bg.GradientStops.Add(new GradientStop(Color.FromRgb(0x5A, 0xC8, 0xFA), 0.0));
            bg.GradientStops.Add(new GradientStop(Color.FromRgb(0x00, 0x7A, 0xFF), 0.5));
            bg.GradientStops.Add(new GradientStop(Color.FromRgb(0x58, 0x56, 0xD6), 1.0));

            Rectangle rectBg = new Rectangle
            {
                Width = 52,
                Height = 52,
                RadiusX = 16,
                RadiusY = 16,
                Fill = bg
            };
            Canvas.SetLeft(rectBg, 6);
            Canvas.SetTop(rectBg, 6);
            canvas.Children.Add(rectBg);

            LinearGradientBrush rim = new LinearGradientBrush();
            rim.MappingMode = BrushMappingMode.Absolute;
            rim.StartPoint = new Point(12, 8);
            rim.EndPoint = new Point(52, 56);
            rim.GradientStops.Add(new GradientStop(Color.FromArgb(0xE6, 0xFF, 0xFF, 0xFF), 0.0));
            rim.GradientStops.Add(new GradientStop(Color.FromArgb(0x33, 0xFF, 0xFF, 0xFF), 0.5));
            rim.GradientStops.Add(new GradientStop(Color.FromArgb(0xA6, 0xFF, 0xFF, 0xFF), 1.0));

            Rectangle rectRim = new Rectangle
            {
                Width = 50,
                Height = 50,
                RadiusX = 15,
                RadiusY = 15,
                Stroke = rim,
                StrokeThickness = 2
            };
            Canvas.SetLeft(rectRim, 7);
            Canvas.SetTop(rectRim, 7);
            canvas.Children.Add(rectRim);

            Ellipse ring = new Ellipse
            {
                Width = 26,
                Height = 26,
                Stroke = new SolidColorBrush(Color.FromArgb(0xEB, 0xFF, 0xFF, 0xFF)),
                StrokeThickness = 2.5
            };
            Canvas.SetLeft(ring, 19);
            Canvas.SetTop(ring, 19);
            canvas.Children.Add(ring);

            Ellipse dot = new Ellipse
            {
                Width = 8,
                Height = 8,
                Fill = new SolidColorBrush(Color.FromArgb(0xD9, 0xFF, 0xFF, 0xFF))
            };
            Canvas.SetLeft(dot, 23);
            Canvas.SetTop(dot, 23);
            canvas.Children.Add(dot);

            vb.Child = canvas;
            return vb;
        }

        public static Border CreateCard(UIElement child, Thickness? padding = null, Thickness? margin = null)
        {
            Border b = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = padding ?? new Thickness(16, 14, 16, 14),
                Margin = margin ?? new Thickness(0, 0, 0, 10),
                Child = child
            };
            b.SetResourceReference(Border.BackgroundProperty, "CardSurfaceBrush");
            b.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            return b;
        }

        public static Border CreateBadge(string text, string fgKey, string bgKey)
        {
            TextBlock tb = new TextBlock
            {
                Text = text,
                FontSize = 11.5,
                FontWeight = FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center
            };
            tb.SetResourceReference(TextBlock.ForegroundProperty, fgKey);

            Border b = new Border
            {
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(8, 3, 8, 3),
                Child = tb,
                VerticalAlignment = VerticalAlignment.Center
            };
            b.SetResourceReference(Border.BackgroundProperty, bgKey);
            return b;
        }

        public static Border CreateInfoBar(string title, string message, string severity)
        {
            string fgKey = "InfoBrush";
            string bgKey = "InfoBgBrush";
            string iconChar = "\u2139";

            if (severity == "success")
            {
                fgKey = "SuccessBrush";
                bgKey = "SuccessBgBrush";
                iconChar = "\u2713";
            }
            else if (severity == "warning")
            {
                fgKey = "WarningBrush";
                bgKey = "WarningBgBrush";
                iconChar = "\u26A0";
            }
            else if (severity == "error")
            {
                fgKey = "ErrorBrush";
                bgKey = "ErrorBgBrush";
                iconChar = "\u2715";
            }

            Grid g = new Grid();
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            Border iconCircle = new Border
            {
                Width = 22,
                Height = 22,
                CornerRadius = new CornerRadius(11),
                Margin = new Thickness(0, 1, 10, 0),
                VerticalAlignment = VerticalAlignment.Top
            };
            iconCircle.SetResourceReference(Border.BackgroundProperty, fgKey);
            TextBlock iconTb = new TextBlock
            {
                Text = iconChar,
                FontSize = 12,
                FontWeight = FontWeights.Bold,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center
            };
            iconTb.SetResourceReference(TextBlock.ForegroundProperty, "AccentTextBrush");
            iconCircle.Child = iconTb;
            g.Children.Add(iconCircle);

            StackPanel sp = new StackPanel();
            Grid.SetColumn(sp, 1);
            if (!string.IsNullOrEmpty(title))
            {
                TextBlock t = new TextBlock
                {
                    Text = title,
                    FontSize = 13,
                    FontWeight = FontWeights.SemiBold,
                    TextWrapping = TextWrapping.Wrap,
                    Margin = new Thickness(0, 0, 0, 2)
                };
                t.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimaryBrush");
                sp.Children.Add(t);
            }
            if (!string.IsNullOrEmpty(message))
            {
                TextBlock m = new TextBlock
                {
                    Text = message,
                    FontSize = 12.5,
                    TextWrapping = TextWrapping.Wrap
                };
                m.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondaryBrush");
                sp.Children.Add(m);
            }
            g.Children.Add(sp);

            Border bar = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14, 10, 14, 10),
                Margin = new Thickness(0, 0, 0, 10),
                Child = g
            };
            bar.SetResourceReference(Border.BackgroundProperty, bgKey);
            bar.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            return bar;
        }

        public static TextBlock CreateText(string text, double fontSize = 13, bool bold = false, string colorKey = "TextPrimaryBrush")
        {
            TextBlock tb = new TextBlock
            {
                Text = text,
                FontSize = fontSize,
                FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
                TextWrapping = TextWrapping.Wrap
            };
            tb.SetResourceReference(TextBlock.ForegroundProperty, colorKey);
            return tb;
        }

        public static void AttachSafeCardClick(Border card, Func<bool> canClick, Action onClick)
        {
            bool pressedInside = false;
            card.MouseLeftButtonDown += (s, e) =>
            {
                if (e.ClickCount == 1 && (canClick == null || canClick()))
                {
                    pressedInside = true;
                }
            };
            card.MouseLeave += (s, e) =>
            {
                pressedInside = false;
            };
            card.MouseLeftButtonUp += (s, e) =>
            {
                if (pressedInside && (canClick == null || canClick()))
                {
                    pressedInside = false;
                    if (onClick != null) onClick();
                }
                else
                {
                    pressedInside = false;
                }
            };
        }

        public static Grid CreateHelpButton(string title, string body)
        {
            return CreateHelpButton(title, () => body);
        }

        public static Grid CreateHelpButton(string title, Func<string> getBody)
        {
            Grid host = new Grid
            {
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(6, 0, 0, 0)
            };

            Button btn = new Button
            {
                Content = "?",
                ToolTip = "查看详细说明"
            };
            btn.SetResourceReference(FrameworkElement.StyleProperty, "HelpButtonStyle");

            TextBlock titleTb = CreateText(title, 12.5, true);
            titleTb.Margin = new Thickness(0, 0, 0, 5);
            TextBlock bodyTb = CreateText("", 12, false, "TextSecondaryBrush");

            StackPanel contentSp = new StackPanel();
            contentSp.Children.Add(titleTb);
            contentSp.Children.Add(bodyTb);

            Border popBorder = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14, 11, 14, 11),
                MaxWidth = 360,
                Margin = new Thickness(8),
                Effect = new DropShadowEffect
                {
                    BlurRadius = 14,
                    ShadowDepth = 3,
                    Opacity = 0.25,
                    Color = Colors.Black
                },
                Child = contentSp
            };
            popBorder.SetResourceReference(Border.BackgroundProperty, "CardSurfaceBrush");
            popBorder.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");

            Popup popup = new Popup
            {
                PlacementTarget = btn,
                Placement = PlacementMode.Bottom,
                StaysOpen = false,
                AllowsTransparency = true,
                Child = popBorder
            };

            btn.Click += (s, e) =>
            {
                e.Handled = true;
                if (popup.IsOpen)
                {
                    popup.IsOpen = false;
                }
                else
                {
                    bodyTb.Text = getBody != null ? (getBody() ?? "") : "";
                    popup.IsOpen = true;
                }
            };

            // Prevent mouse down/up on the ? button from triggering parent card clicks
            btn.PreviewMouseLeftButtonDown += (s, e) => { e.Handled = false; };
            btn.MouseLeftButtonUp += (s, e) => { e.Handled = true; };

            host.Children.Add(btn);
            host.Children.Add(popup);
            return host;
        }

        public static Grid CreateRadioDot(out Border outerRing, out Ellipse innerDot)
        {
            Grid g = new Grid
            {
                Width = 18,
                Height = 18,
                VerticalAlignment = VerticalAlignment.Top,
                Margin = new Thickness(0, 2, 12, 0)
            };

            outerRing = new Border
            {
                Width = 18,
                Height = 18,
                CornerRadius = new CornerRadius(9),
                BorderThickness = new Thickness(1.6)
            };
            outerRing.SetResourceReference(Border.BorderBrushProperty, "ControlBottomBorderBrush");
            outerRing.SetResourceReference(Border.BackgroundProperty, "ControlFillBrush");

            innerDot = new Ellipse
            {
                Width = 8,
                Height = 8,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
                Visibility = Visibility.Collapsed
            };
            innerDot.SetResourceReference(Shape.FillProperty, "AccentBrush");

            g.Children.Add(outerRing);
            g.Children.Add(innerDot);
            return g;
        }

        public static string FormatBytes(ulong bytes)
        {
            if (bytes >= 1024UL * 1024UL * 1024UL)
                return string.Format("{0:F2} GB", bytes / (1024.0 * 1024.0 * 1024.0));
            if (bytes >= 1024UL * 1024UL)
                return string.Format("{0:F1} MB", bytes / (1024.0 * 1024.0));
            if (bytes >= 1024UL)
                return string.Format("{0:F0} KB", bytes / 1024.0);
            return string.Format("{0} B", bytes);
        }
    }
}

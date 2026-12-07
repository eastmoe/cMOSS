using System;
using System.Windows;

namespace cMOSS.Installer.Setup.Pages
{
    internal interface IWizardPage
    {
        string StepTitle { get; }
        string PageTitle { get; }
        string PageSubtitle { get; }
        string NextButtonText { get; }
        bool CanGoBack { get; }
        bool CanGoNext { get; }
        bool IsBusy { get; }

        UIElement View { get; }

        void OnEnter(SetupState state, IWizardHost host);
        bool OnNext(SetupState state, IWizardHost host);
    }

    internal interface IWizardHost
    {
        void RefreshNavButtons();
        void OnWorkflowModeChanged();
        void GoNext();
        void GoBack();
        IntPtr WindowHandle { get; }
    }
}

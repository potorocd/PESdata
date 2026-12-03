// PESdata.exe launcher.
// install.bat compiles this file into PESdata.exe with the C# compiler that
// ships with Windows (.NET Framework 4). It simply runs "Start PESdata.bat"
// from the same folder, which activates the PESdata environment and starts
// the app. The console window stays open: it shows progress and errors.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("PESdata")]
[assembly: System.Reflection.AssemblyProduct("PESdata")]
[assembly: System.Reflection.AssemblyDescription("Starts PESdata")]

static class PESdataLauncher
{
    [STAThread]
    static int Main()
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string bat = Path.Combine(dir, "Start PESdata.bat");

        if (!File.Exists(bat))
        {
            MessageBox.Show(
                "PESdata is not installed yet.\n\nPlease double-click install.bat in this folder first.",
                "PESdata", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return 1;
        }

        try
        {
            ProcessStartInfo psi = new ProcessStartInfo("cmd.exe", "/c \"\"" + bat + "\"\"");
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = false;
            Process.Start(psi);
            return 0;
        }
        catch (Exception e)
        {
            MessageBox.Show("Could not start PESdata:\n\n" + e.Message,
                "PESdata", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}

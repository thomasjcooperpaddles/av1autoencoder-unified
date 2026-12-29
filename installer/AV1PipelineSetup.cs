// AV1PipelineSetup.cs, the Windows installer. Built with the csc.exe that
// ships in Windows (Framework64\v4.0.30319), so there's no toolchain to
// install and the result is one exe. That compiler is C# 5 only: no string
// interpolation, no ?. and no out var. build_installer.ps1 embeds the Python
// modules and the config template as resources.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace AV1PipelineSetup
{
    // Each install step is an object, so the window can show a step count and
    // name the one that failed.
    internal delegate bool StepAction();

    internal class Step
    {
        public string Name;
        public StepAction Run;
        public bool Fatal;

        public Step(string name, StepAction run, bool fatal)
        {
            Name = name;
            Run = run;
            Fatal = fatal;
        }
    }

    public class MainForm : Form
    {
        // Payload. Names have to match the /resource: switches in
        // build_installer.ps1.
        private static readonly string[] PayloadFiles = new string[] {
            "av1_pipeline_v0_1.py",
            "av1_pipeline_gui_v0_1.py",
            "av1_metadata.py",
            "av1_subs.py",
            "av1_warp.py",
            "av1_upscale_cuda.py",
            "av1_hardware.py"
        };

        // Seed files only get written on a first install. The pipeline adds to
        // the universe table as films come in, a reinstall can't put an old
        // copy back.
        private static readonly string[] SeedFiles = new string[] {
            "av1_universe_order.json"
        };

        private const string ConfigResource = "payload.av1_pipeline_config.txt";
        private const string PipelineVersion = "0.320";

        // Python packages the pipeline imports. psutil and argostranslate
        // were BOTH missing from the previous installer's pip line while
        // being imported by the code - psutil for the CPU cap and every
        // resource sample, argostranslate for the whole translation path.
        // Pinned so every new PC gets the tested set. An entry may hold
        // several packages separated by spaces; they go to pip as separate
        // arguments in one install.
        private static readonly string[] PipPackages = new string[] {
            "numpy==2.4.6",
            "scipy==1.18.1",
            "guessit==4.5.5 rebulk==6.0.4",
            "psutil==7.2.2",
            "argostranslate==1.11.0 ctranslate2==4.9.4 sentencepiece==0.2.3 stanza==1.10.1",
            "pillow==13.0.0"
        };

        private TextBox _dest;
        private TextBox _input;
        private TextBox _output;
        private TextBox _tmdb;
        private CheckBox _whisper;
        private CheckBox _shortcut;
        private CheckBox _upscaler;
        private TextBox _log;
        private ProgressBar _bar;
        private Label _status;
        private Button _install;
        private Button _close;
        private Button _browseDest;
        private Button _browseIn;
        private Button _browseOut;

        private Thread _worker;
        private volatile bool _running;
        private string _python = "";
        private string _installRoot = "";
        private int _warnings;

        public MainForm()
        {
            BuildUi();
        }

        // The window.
        private void BuildUi()
        {
            Text = "AV1 Pipeline Setup  " + PipelineVersion;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(760, 660);
            MinimumSize = new Size(700, 560);
            Font = new Font("Segoe UI", 9f);

            Label head = new Label();
            head.Text = "AV1 Pipeline " + PipelineVersion;
            head.Font = new Font("Segoe UI", 15f, FontStyle.Bold);
            head.SetBounds(16, 12, 500, 30);
            Controls.Add(head);

            Label sub = new Label();
            sub.Text = "Unattended batch re-encoder. Installs the pipeline, "
                     + "Python, ffmpeg, MKVToolNix and the helper tools.";
            sub.SetBounds(18, 42, 720, 20);
            sub.ForeColor = Color.FromArgb(90, 90, 90);
            Controls.Add(sub);

            int y = 74;
            _dest = AddPathRow("Install to", DefaultInstallDir(), ref y,
                               out _browseDest);
            _input = AddPathRow("Source video folder", DefaultMediaDir("Input"),
                                ref y, out _browseIn);
            _output = AddPathRow("Finished output folder",
                                 DefaultMediaDir("Output"), ref y,
                                 out _browseOut);

            Label lk = new Label();
            lk.Text = "TMDB API key";
            lk.SetBounds(18, y + 4, 130, 20);
            Controls.Add(lk);
            _tmdb = new TextBox();
            _tmdb.SetBounds(152, y, 460, 24);
            Controls.Add(_tmdb);
            Label lk2 = new Label();
            lk2.Text = "optional - naming and artwork lookup works without it, "
                     + "just less well. Free at themoviedb.org.";
            lk2.SetBounds(154, y + 26, 600, 18);
            lk2.ForeColor = Color.FromArgb(110, 110, 110);
            Controls.Add(lk2);
            y += 52;

            _whisper = new CheckBox();
            _whisper.Text = "Download the whisper speech model "
                          + "(1.6 GB, once) - generates subtitles for files "
                          + "that have none";
            _whisper.SetBounds(18, y, 700, 22);
            _whisper.Checked = true;
            Controls.Add(_whisper);
            y += 24;

            _upscaler = new CheckBox();
            _upscaler.Text = "Download Real-ESRGAN - AI upscaler for sources "
                           + "below 1080 lines";
            _upscaler.SetBounds(18, y, 700, 22);
            _upscaler.Checked = true;
            Controls.Add(_upscaler);
            y += 24;

            _shortcut = new CheckBox();
            _shortcut.Text = "Create a desktop shortcut";
            _shortcut.SetBounds(18, y, 400, 22);
            _shortcut.Checked = true;
            Controls.Add(_shortcut);
            y += 32;

            _status = new Label();
            _status.Text = "Ready.";
            _status.SetBounds(18, y, 600, 18);
            _status.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
            Controls.Add(_status);
            y += 22;

            _bar = new ProgressBar();
            _bar.SetBounds(18, y, 724, 16);
            _bar.Anchor = AnchorStyles.Top | AnchorStyles.Left
                        | AnchorStyles.Right;
            Controls.Add(_bar);
            y += 24;

            _log = new TextBox();
            _log.Multiline = true;
            _log.ReadOnly = true;
            _log.ScrollBars = ScrollBars.Vertical;
            _log.BackColor = Color.FromArgb(24, 24, 24);
            _log.ForeColor = Color.FromArgb(215, 215, 215);
            _log.Font = new Font("Consolas", 8.75f);
            _log.SetBounds(18, y, 724, ClientSize.Height - y - 58);
            _log.Anchor = AnchorStyles.Top | AnchorStyles.Left
                        | AnchorStyles.Right | AnchorStyles.Bottom;
            Controls.Add(_log);

            _install = new Button();
            _install.Text = "Install";
            _install.SetBounds(560, ClientSize.Height - 44, 88, 30);
            _install.Anchor = AnchorStyles.Bottom | AnchorStyles.Right;
            _install.Click += new EventHandler(OnInstall);
            Controls.Add(_install);

            _close = new Button();
            _close.Text = "Close";
            _close.SetBounds(654, ClientSize.Height - 44, 88, 30);
            _close.Anchor = AnchorStyles.Bottom | AnchorStyles.Right;
            _close.Click += new EventHandler(OnClose);
            Controls.Add(_close);

            FormClosing += new FormClosingEventHandler(OnFormClosing);
        }

        private TextBox AddPathRow(string label, string value, ref int y,
                                   out Button browse)
        {
            Label l = new Label();
            l.Text = label;
            l.SetBounds(18, y + 4, 130, 20);
            Controls.Add(l);

            TextBox t = new TextBox();
            t.SetBounds(152, y, 500, 24);
            t.Text = value;
            t.Anchor = AnchorStyles.Top | AnchorStyles.Left
                     | AnchorStyles.Right;
            Controls.Add(t);

            Button b = new Button();
            b.Text = "Browse";
            b.SetBounds(660, y - 1, 82, 26);
            b.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            b.Tag = t;
            b.Click += new EventHandler(OnBrowse);
            Controls.Add(b);

            browse = b;
            y += 32;
            return t;
        }

        private void OnBrowse(object sender, EventArgs e)
        {
            Button b = (Button)sender;
            TextBox t = (TextBox)b.Tag;
            FolderBrowserDialog d = new FolderBrowserDialog();
            d.Description = "Choose a folder";
            try
            {
                if (Directory.Exists(t.Text))
                {
                    d.SelectedPath = t.Text;
                }
            }
            catch (Exception) { }
            if (d.ShowDialog(this) == DialogResult.OK)
            {
                t.Text = d.SelectedPath;
            }
        }

        private void OnClose(object sender, EventArgs e)
        {
            Close();
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            if (!_running)
            {
                return;
            }
            DialogResult r = MessageBox.Show(this,
                "The installation is still running. Closing now can leave a "
                + "half-installed folder behind.\r\n\r\nClose anyway?",
                "AV1 Pipeline Setup", MessageBoxButtons.YesNo,
                MessageBoxIcon.Warning);
            if (r != DialogResult.Yes)
            {
                e.Cancel = true;
            }
        }

        // Logging. Steps run on a worker thread so these marshal back to the
        // UI thread.
        private void Log(string text)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(Log), new object[] { text });
                return;
            }
            _log.AppendText(text + "\r\n");
        }

        private void LogHead(string text)
        {
            Log("");
            Log("=== " + text + " " + new string('=',
                Math.Max(4, 62 - text.Length)));
        }

        private void Warn(string text)
        {
            _warnings++;
            Log("  ! " + text);
        }

        private void SetStatus(string text, int done, int total)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string, int, int>(SetStatus),
                            new object[] { text, done, total });
                return;
            }
            _status.Text = text;
            _bar.Maximum = Math.Max(1, total);
            _bar.Value = Math.Min(_bar.Maximum, Math.Max(0, done));
        }

        private void SetBusy(bool busy)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<bool>(SetBusy), new object[] { busy });
                return;
            }
            _running = busy;
            _install.Enabled = !busy;
            _dest.Enabled = !busy;
            _input.Enabled = !busy;
            _output.Enabled = !busy;
            _tmdb.Enabled = !busy;
            _whisper.Enabled = !busy;
            _upscaler.Enabled = !busy;
            _shortcut.Enabled = !busy;
            _browseDest.Enabled = !busy;
            _browseIn.Enabled = !busy;
            _browseOut.Enabled = !busy;
        }

        // Process runner, streams both pipes into the log live. A timeout
        // kills that one process and returns 124, a failed start returns 127.
        private int RunCapture(string exe, string args, string workdir,
                               int timeoutSec)
        {
            Log("  > " + exe + " " + args);
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = exe;
            psi.Arguments = args;
            psi.UseShellExecute = false;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.CreateNoWindow = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            if (!string.IsNullOrEmpty(workdir) && Directory.Exists(workdir))
            {
                psi.WorkingDirectory = workdir;
            }
            try
            {
                Process p = new Process();
                p.StartInfo = psi;
                p.OutputDataReceived += new DataReceivedEventHandler(OnOut);
                p.ErrorDataReceived += new DataReceivedEventHandler(OnOut);
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                if (!p.WaitForExit(timeoutSec * 1000))
                {
                    Warn("timed out after " + timeoutSec + " s; killing it");
                    try { p.Kill(); }
                    catch (Exception) { }
                    return 124;
                }
                // WaitForExit(int) can return before the async readers drain.
                // Only the plain WaitForExit() flushes them.
                p.WaitForExit();
                return p.ExitCode;
            }
            catch (Exception ex)
            {
                Warn("could not run " + exe + ": " + ex.Message);
                return 127;
            }
        }

        private void OnOut(object sender, DataReceivedEventArgs e)
        {
            if (e.Data == null)
            {
                return;
            }
            string s = e.Data.TrimEnd();
            if (s.Length == 0)
            {
                return;
            }
            if (s.Length > 200)
            {
                s = s.Substring(0, 200) + " ...";
            }
            Log("    " + s);
        }

        private string CaptureOne(string exe, string args, int timeoutSec)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = exe;
            psi.Arguments = args;
            psi.UseShellExecute = false;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.CreateNoWindow = true;
            try
            {
                Process p = Process.Start(psi);
                string outp = p.StandardOutput.ReadToEnd();
                p.StandardError.ReadToEnd();
                if (!p.WaitForExit(timeoutSec * 1000))
                {
                    try { p.Kill(); }
                    catch (Exception) { }
                    return "";
                }
                return outp.Trim();
            }
            catch (Exception)
            {
                return "";
            }
        }

        private static string Which(string exe)
        {
            try
            {
                string path = Environment.GetEnvironmentVariable("PATH");
                if (path == null)
                {
                    return "";
                }
                string[] exts = new string[] { ".exe", ".cmd", ".bat", "" };
                foreach (string dir in path.Split(';'))
                {
                    if (dir.Trim().Length == 0)
                    {
                        continue;
                    }
                    foreach (string ext in exts)
                    {
                        try
                        {
                            string c = Path.Combine(dir.Trim(), exe + ext);
                            if (File.Exists(c))
                            {
                                return c;
                            }
                        }
                        catch (Exception) { }
                    }
                }
            }
            catch (Exception) { }
            return "";
        }

        // Children get this process's environment, so a PATH entry winget just
        // added is invisible until it's re-read from the registry. Without
        // this you had to close the installer and start it again after Python
        // went in.
        private void RefreshPath()
        {
            try
            {
                string machine = (string)Microsoft.Win32.Registry.GetValue(
                    "HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control"
                    + "\\Session Manager\\Environment", "Path", "");
                string user = (string)Microsoft.Win32.Registry.GetValue(
                    "HKEY_CURRENT_USER\\Environment", "Path", "");
                string combined = (machine == null ? "" : machine);
                if (!string.IsNullOrEmpty(user))
                {
                    combined = combined + ";" + user;
                }
                if (combined.Trim().Length > 0)
                {
                    Environment.SetEnvironmentVariable("PATH", combined);
                }
            }
            catch (Exception ex)
            {
                Log("    (could not refresh PATH: " + ex.Message + ")");
            }
        }

        // Defaults. Install goes to %LOCALAPPDATA%\AV1Pipeline, media folders
        // to Videos\AV1Pipeline (Documents if there's no Videos).
        private static string DefaultInstallDir()
        {
            string b = Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(b, "AV1Pipeline");
        }

        private static string DefaultMediaDir(string leaf)
        {
            string b = Environment.GetFolderPath(
                Environment.SpecialFolder.MyVideos);
            if (string.IsNullOrEmpty(b))
            {
                b = Environment.GetFolderPath(
                    Environment.SpecialFolder.MyDocuments);
            }
            return Path.Combine(Path.Combine(b, "AV1Pipeline"), leaf);
        }

        private void OnInstall(object sender, EventArgs e)
        {
            _installRoot = _dest.Text.Trim();
            if (_installRoot.Length == 0)
            {
                MessageBox.Show(this, "Choose a folder to install into.",
                                "AV1 Pipeline Setup");
                return;
            }
            _log.Clear();
            _warnings = 0;
            SetBusy(true);
            _worker = new Thread(new ThreadStart(Work));
            _worker.IsBackground = true;
            _worker.SetApartmentState(ApartmentState.STA);
            _worker.Start();
        }

        private void Work()
        {
            // The fourteen steps. true means a failure stops the install,
            // false means it's optional and the run keeps going. Nothing gets
            // undone on a stop.
            List<Step> steps = new List<Step>();
            steps.Add(new Step("Checking this machine", StepSurvey, true));
            steps.Add(new Step("Stopping anything already running",
                               StepStopRunning, false));
            steps.Add(new Step("Writing the pipeline files", StepFiles, true));
            steps.Add(new Step("Installing Python", StepPython, true));
            steps.Add(new Step("Installing Python packages", StepPip, true));
            steps.Add(new Step("Installing ffmpeg", StepFfmpeg, true));
            steps.Add(new Step("Installing MKVToolNix", StepMkvToolNix, true));
            steps.Add(new Step("Fetching dovi_tool", StepDoviTool, false));
            steps.Add(new Step("Fetching Real-ESRGAN", StepRealesrgan, false));
            steps.Add(new Step("Fetching the whisper model", StepWhisper,
                               false));
            steps.Add(new Step("Writing the configuration", StepConfig, true));
            steps.Add(new Step("Matching the settings to this computer",
                               StepHardware, false));
            steps.Add(new Step("Creating shortcuts", StepShortcuts, false));
            steps.Add(new Step("Verifying the installation", StepVerify, true));

            Log("AV1 Pipeline Setup " + PipelineVersion);
            Log("Started " + DateTime.Now.ToString(
                "yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture));
            Log("Installing into: " + _installRoot);

            bool ok = true;
            for (int i = 0; i < steps.Count; i++)
            {
                Step s = steps[i];
                SetStatus(string.Format("Step {0} of {1}: {2}",
                                        i + 1, steps.Count, s.Name),
                          i, steps.Count);
                LogHead(s.Name);
                bool good;
                try
                {
                    good = s.Run();
                }
                catch (Exception ex)
                {
                    Log("  ! " + ex.GetType().Name + ": " + ex.Message);
                    good = false;
                }
                if (!good && s.Fatal)
                {
                    Log("");
                    Log("INSTALLATION STOPPED at: " + s.Name);
                    Log("Nothing above this line was undone. Fix the problem "
                        + "and run the installer again - it is safe to "
                        + "repeat, and your settings are backed up.");
                    SetStatus("Stopped: " + s.Name, steps.Count, steps.Count);
                    ok = false;
                    break;
                }
                if (!good)
                {
                    Warn("this step did not complete, but it is optional; "
                         + "carrying on");
                }
            }

            if (ok)
            {
                SetStatus("Finished.", steps.Count, steps.Count);
                LogHead("Done");
                Log("The AV1 Pipeline is installed in " + _installRoot);
                Log("");
                Log("  Source folder : " + _input.Text.Trim());
                Log("  Output folder : " + _output.Text.Trim());
                Log("  Config file   : " + Path.Combine(_installRoot,
                    "av1_pipeline_config.txt"));
                Log("");
                Log("Start it from the desktop shortcut, or from "
                    + Path.Combine(_installRoot, "AV1 Pipeline.cmd"));
                if (_warnings > 0)
                {
                    Log("");
                    Log(string.Format("{0} warning(s) above. The pipeline "
                        + "will run; some optional tool may be missing.",
                        _warnings));
                }
            }
            SetBusy(false);
        }

        // Step 1, look at the machine. Windows version, free space, fixed
        // disks (the pipeline picks its scratch disk from these), and the
        // card. The card is the biggest speed difference there is, so say up
        // front whether it encodes on the GPU or the CPU.
        private bool StepSurvey()
        {
            Log("  Windows       : " + Environment.OSVersion.VersionString
                + (Environment.Is64BitOperatingSystem ? "  (64-bit)"
                                                      : "  (32-bit)"));
            Log("  Processors    : " + Environment.ProcessorCount
                + " logical");
            if (!Environment.Is64BitOperatingSystem)
            {
                Log("  ! This needs 64-bit Windows.");
                return false;
            }

            try
            {
                string root = Path.GetPathRoot(Path.GetFullPath(_installRoot));
                DriveInfo di = new DriveInfo(root);
                Log(string.Format("  Install drive : {0} {1:N1} GB free",
                    root, di.AvailableFreeSpace / 1073741824.0));
            }
            catch (Exception) { }

            Log("  Fixed disks   :");
            bool anyRoom = false;
            try
            {
                foreach (DriveInfo di in DriveInfo.GetDrives())
                {
                    if (di.DriveType != DriveType.Fixed || !di.IsReady)
                    {
                        continue;
                    }
                    double freeGb = di.AvailableFreeSpace / 1073741824.0;
                    Log(string.Format("      {0}  {1,8:N1} GB free of "
                        + "{2,8:N1} GB", di.Name, freeGb,
                        di.TotalSize / 1073741824.0));
                    if (freeGb >= 50.0)
                    {
                        anyRoom = true;
                    }
                }
            }
            catch (Exception) { }
            if (!anyRoom)
            {
                Warn("no fixed disk has 50 GB free. The pipeline needs room "
                     + "for working files - roughly three times the size of "
                     + "the largest video it processes.");
            }

            string smi = Which("nvidia-smi");
            if (smi.Length == 0)
            {
                string c = "C:\\Program Files\\NVIDIA Corporation\\NVSMI"
                         + "\\nvidia-smi.exe";
                if (File.Exists(c))
                {
                    smi = c;
                }
            }
            if (smi.Length == 0)
            {
                Log("  Graphics      : no NVIDIA card detected");
                Log("                  Encoding will run on the CPU. That is "
                    + "slower but the quality is at least as good.");
                return true;
            }
            string name = CaptureOne(smi, "--query-gpu=name "
                                     + "--format=csv,noheader", 30);
            if (name.Length == 0)
            {
                Log("  Graphics      : NVIDIA driver present, card not "
                    + "readable");
                return true;
            }
            string first = name.Split('\n')[0].Trim();
            Log("  Graphics      : " + first);
            Log("  " + DescribeGpu(first));
            return true;
        }

        // Card description for the log only, same rules as gpu_generation() in
        // the pipeline. The pipeline's own test encode decides. RTX A boards
        // get checked first.
        private static string DescribeGpu(string name)
        {
            string low = name.ToLowerInvariant();
            if (Regex.IsMatch(low, "\\brtx\\s*a\\d{3,4}\\b"))
            {
                return "                  Ampere professional card: decodes "
                     + "AV1, cannot encode it. The CPU encoder will be used.";
            }
            Match m = Regex.Match(low, "\\b(?:rtx|gtx)\\s*(\\d{4})\\b");
            if (m.Success)
            {
                int n = int.Parse(m.Groups[1].Value,
                                  CultureInfo.InvariantCulture);
                if (n >= 5000 && n <= 5999)
                {
                    return "                  RTX 50 series (Blackwell): has "
                         + "an AV1 encoder. Full speed.";
                }
                if (n >= 4000 && n <= 4999)
                {
                    return "                  RTX 40 series (Ada): has an AV1 "
                         + "encoder. Full speed.";
                }
                if (n >= 3000 && n <= 3999)
                {
                    return "                  RTX 30 series (Ampere): decodes "
                         + "AV1 but has no AV1 ENCODER - that is a silicon "
                         + "limit, not a driver one.\r\n"
                         + "                  Nothing is wrong and nothing "
                         + "needs fixing: the pipeline uses the CPU encoder "
                         + "instead and every file still completes.\r\n"
                         + "                  Expect hours per film rather "
                         + "than minutes. The picture quality is at least as "
                         + "good.";
                }
                return "                  This generation has no AV1 encoder. "
                     + "The CPU encoder will be used.";
            }
            return "                  Card not recognised. The pipeline runs "
                 + "a test encode at startup and uses whatever works.";
        }

        // Step 2, stop anything holding the files. Only a python whose exe
        // sits in the install folder (0.287). A process whose path can't be
        // read is someone else's and gets left alone, it used to fall through
        // to Kill() (audit 2026-10-21). python.exe usually lives in Program
        // Files, so this rarely finds anything.
        private bool StepStopRunning()
        {
            string[] names = new string[] { "python", "pythonw" };
            int killed = 0;
            foreach (string n in names)
            {
                try
                {
                    Process[] ps = Process.GetProcessesByName(n);
                    foreach (Process p in ps)
                    {
                        string cl = "";
                        try
                        {
                            cl = p.MainModule.FileName;
                        }
                        catch (Exception) { }
                        if (cl.Length == 0 || _installRoot.Length == 0
                            || cl.IndexOf(_installRoot,
                                StringComparison.OrdinalIgnoreCase) < 0)
                        {
                            continue;
                        }
                        try
                        {
                            p.Kill();
                            killed++;
                        }
                        catch (Exception) { }
                    }
                }
                catch (Exception) { }
            }
            Log(killed == 0 ? "  nothing of ours was running"
                            : "  stopped " + killed + " process(es)");
            return true;
        }

        // Step 3, unpack. The config gets backed up before anything is written
        // so an upgrade never costs anyone their settings.
        private bool StepFiles()
        {
            Directory.CreateDirectory(_installRoot);

            string cfg = Path.Combine(_installRoot,
                                      "av1_pipeline_config.txt");
            if (File.Exists(cfg))
            {
                string bak = Path.Combine(_installRoot,
                    "av1_pipeline_config.backup-"
                    + DateTime.Now.ToString("yyyyMMdd-HHmmss",
                        CultureInfo.InvariantCulture) + ".txt");
                File.Copy(cfg, bak, true);
                Log("  existing settings backed up to "
                    + Path.GetFileName(bak));
            }

            foreach (string f in PayloadFiles)
            {
                byte[] data = ReadResource("payload." + f);
                if (data == null)
                {
                    Log("  ! payload missing from this installer: " + f);
                    return false;
                }
                string dest = Path.Combine(_installRoot, f);
                File.WriteAllBytes(dest, data);
                Log(string.Format("  wrote {0,-28} {1,8:N0} bytes",
                                  f, data.Length));
            }

            foreach (string f in SeedFiles)
            {
                string dest = Path.Combine(_installRoot, f);
                if (File.Exists(dest))
                {
                    Log(string.Format("  kept  {0,-28} (already there)", f));
                    continue;
                }
                byte[] data = ReadResource("payload." + f);
                if (data == null)
                {
                    Log("  - not in this installer: " + f);
                    continue;
                }
                File.WriteAllBytes(dest, data);
                Log(string.Format("  wrote {0,-28} {1,8:N0} bytes",
                                  f, data.Length));
            }

            StringBuilder cmd = new StringBuilder();
            cmd.AppendLine("@echo off");
            cmd.AppendLine("rem AV1 Pipeline launcher");
            cmd.AppendLine("start \"\" pythonw "
                           + "\"%~dp0av1_pipeline_gui_v0_1.py\"");
            File.WriteAllText(Path.Combine(_installRoot, "AV1 Pipeline.cmd"),
                              cmd.ToString(), Encoding.ASCII);
            Log("  wrote AV1 Pipeline.cmd");

            File.WriteAllText(
                Path.Combine(_installRoot, "installed_version.txt"),
                "AV1 Pipeline V" + PipelineVersion + " installed "
                + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss",
                    CultureInfo.InvariantCulture) + "\r\n"
                + "Build numbers move by 0.001 on every change.\r\n",
                Encoding.ASCII);
            return true;
        }

        private static byte[] ReadResource(string name)
        {
            Assembly a = Assembly.GetExecutingAssembly();
            Stream s = a.GetManifestResourceStream(name);
            if (s == null)
            {
                return null;
            }
            using (s)
            {
                MemoryStream ms = new MemoryStream();
                byte[] buf = new byte[65536];
                int n;
                while ((n = s.Read(buf, 0, buf.Length)) > 0)
                {
                    ms.Write(buf, 0, n);
                }
                return ms.ToArray();
            }
        }

        // Step 4, Python. Uses a working one if it's here, otherwise winget
        // installs 3.14. The Store's python.exe stub reports no version,
        // that's how it gets spotted.
        private bool StepPython()
        {
            _python = FindPython();
            if (_python.Length > 0)
            {
                string v = CaptureOne(_python, "--version", 30);
                Log("  already installed: " + v + "  (" + _python + ")");
                WriteLauncher();
                return true;
            }
            string winget = Which("winget");
            if (winget.Length == 0)
            {
                Log("  ! winget is not available on this machine, so Python "
                    + "cannot be installed automatically.");
                Log("  ! Install Python 3.14 from python.org, tick 'Add "
                    + "python.exe to PATH', then run this installer again.");
                return false;
            }
            Log("  installing Python 3.14 - this can take a few minutes");
            RunCapture(winget, "install --id Python.Python.3.14 -e "
                       + "--accept-source-agreements "
                       + "--accept-package-agreements --disable-interactivity",
                       null, 1800);
            RefreshPath();
            _python = FindPython();
            if (_python.Length == 0)
            {
                Log("  ! Python still does not resolve. It may need a new "
                    + "sign-in to appear on PATH.");
                Log("  ! Close this window, open it again, and re-run the "
                    + "installer - everything done so far will be kept.");
                return false;
            }
            Log("  installed: " + CaptureOne(_python, "--version", 30));
            WriteLauncher();
            return true;
        }

        // The launcher names the Python the packages go into. A plain
        // "pythonw" starts whichever is first on PATH, and the window then
        // opened on one without the upscaler's libraries (0.319).
        private void WriteLauncher()
        {
            string w = Path.Combine(Path.GetDirectoryName(_python),
                                    "pythonw.exe");
            if (!File.Exists(w))
            {
                w = _python;
            }
            // Paths under the user's folder are written as variables: an
            // accent in the user name cannot be stored in this file.
            string cmdPath = w;
            string local = Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData);
            if (local.Length > 0 && w.StartsWith(local + "\\",
                    StringComparison.OrdinalIgnoreCase))
            {
                cmdPath = "%LOCALAPPDATA%" + w.Substring(local.Length);
            }
            File.WriteAllText(Path.Combine(_installRoot, "AV1 Pipeline.cmd"),
                "@echo off\r\nrem AV1 Pipeline launcher\r\nstart \"\" \""
                + cmdPath + "\" \"%~dp0av1_pipeline_gui_v0_1.py\"\r\n",
                Encoding.ASCII);
            Log("  launcher uses " + w);
        }

        // Looks for 3.14 first: the pinned packages are built for it, and on
        // a computer with several Pythons the newest one is often first on
        // PATH without any of them (0.319).
        private string FindPython()
        {
            string py314 = "";
            string pyLauncher = Which("py");
            if (pyLauncher.Length > 0)
            {
                py314 = CaptureOne(pyLauncher,
                    "-3.14 -c \"import sys;print(sys.executable)\"", 20);
            }
            string[] known = new string[] {
                py314,
                Path.Combine(Environment.GetFolderPath(
                    Environment.SpecialFolder.LocalApplicationData),
                    "Programs\\Python\\Python314\\python.exe"),
                "C:\\Program Files\\Python314\\python.exe"
            };
            foreach (string k in known)
            {
                if (k.Length > 0 && k.IndexOfAny(Path.GetInvalidPathChars())
                    < 0 && File.Exists(k))
                {
                    return k;
                }
            }
            string p = Which("python");
            if (p.Length > 0)
            {
                string v = CaptureOne(p, "--version", 20);
                if (v.IndexOf("Python 3.",
                              StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    return p;
                }
            }
            string launcher = Which("py");
            if (launcher.Length > 0)
            {
                string v = CaptureOne(launcher, "-3 --version", 20);
                if (v.IndexOf("Python 3.",
                              StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    string real = CaptureOne(launcher,
                        "-3 -c \"import sys;print(sys.executable)\"", 20);
                    if (real.Length > 0 && File.Exists(real))
                    {
                        return real;
                    }
                }
            }
            string bases = Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData);
            string progs = Path.Combine(bases, "Programs\\Python");
            try
            {
                if (Directory.Exists(progs))
                {
                    string[] dirs = Directory.GetDirectories(progs);
                    Array.Sort(dirs);
                    Array.Reverse(dirs);
                    foreach (string d in dirs)
                    {
                        string c = Path.Combine(d, "python.exe");
                        if (File.Exists(c))
                        {
                            return c;
                        }
                    }
                }
            }
            catch (Exception) { }
            for (int v = 14; v >= 10; v--)
            {
                string c = "C:\\Program Files\\Python3" + v + "\\python.exe";
                if (File.Exists(c))
                {
                    return c;
                }
            }
            return "";
        }

        // Step 5, packages, one at a time so a failure names itself.
        // argostranslate and psutil only warn when they fail.
        private bool StepPip()
        {
            if (_python.Length == 0)
            {
                return false;
            }
            // Bring pip itself to the pinned version first. Its exit code is
            // not checked.
            RunCapture(_python, "-m pip install pip==26.3.1", null, 900);
            // One at a time so a single failure names itself. argos in
            // particular pulls a large dependency tree and is the one
            // most likely to be unavailable for a brand new Python.
            bool allOk = true;
            foreach (string pkg in PipPackages)
            {
                Log("  installing " + pkg);
                int rc = RunCapture(_python,
                    "-m pip install --disable-pip-version-check " + pkg,
                    null, 1800);
                if (rc != 0)
                {
                    if (pkg.StartsWith("argostranslate",
                                       StringComparison.Ordinal))
                    {
                        Warn("argostranslate would not install. Everything "
                             + "works except translating generated subtitles "
                             + "into another language.");
                    }
                    else if (pkg.StartsWith("psutil", StringComparison.Ordinal))
                    {
                        Warn("psutil would not install. The pipeline runs, "
                             + "but the CPU cap and the resource logging are "
                             + "reduced.");
                    }
                    else
                    {
                        Log("  ! " + pkg + " failed to install and is "
                            + "required.");
                        allOk = false;
                    }
                }
            }
            if (!allOk)
            {
                return false;
            }
            string check = CaptureOne(_python,
                "-c \"import numpy,scipy,guessit;print('imports ok')\"", 180);
            Log("  " + (check.Length > 0 ? check
                                         : "import check produced nothing"));
            return check.IndexOf("imports ok") >= 0;
        }

        // Steps 6 and 7, ffmpeg and MKVToolNix from PATH, or winget installs
        // them. Which encoder gets used is decided by the pipeline's test
        // encode, not here.
        private bool StepFfmpeg()
        {
            string ff = Which("ffmpeg");
            if (ff.Length == 0)
            {
                string winget = Which("winget");
                if (winget.Length == 0)
                {
                    Log("  ! winget not available; install ffmpeg by hand "
                        + "and put it on PATH.");
                    return false;
                }
                Log("  installing ffmpeg (Gyan full build)");
                RunCapture(winget, "install --id Gyan.FFmpeg -e --version 9.1 "
                           + "--accept-source-agreements "
                           + "--accept-package-agreements "
                           + "--disable-interactivity", null, 2400);
                RefreshPath();
                ff = Which("ffmpeg");
            }
            if (ff.Length == 0)
            {
                Log("  ! ffmpeg still does not resolve on PATH.");
                return false;
            }
            string ver = CaptureOne(ff, "-hide_banner -version", 60);
            string firstLine = ver.Split('\n')[0].Trim();
            Log("  " + firstLine);
            Log("  (this installer pins ffmpeg 9.1, the tested version; "
                + "the pipeline probes "
                + "ffmpeg for what it supports at startup rather than "
                + "assuming, so another build is expected to work - the "
                + "verify step below is what confirms it)");

            string enc = CaptureOne(ff, "-hide_banner -encoders", 60);
            bool nv = enc.IndexOf("av1_nvenc") >= 0;
            bool sv = enc.IndexOf("libsvtav1") >= 0;
            Log("  av1_nvenc (GPU encoder) : " + (nv ? "present" : "MISSING"));
            Log("  libsvtav1 (CPU encoder) : " + (sv ? "present" : "MISSING"));
            if (!nv && !sv)
            {
                Log("  ! This ffmpeg cannot produce AV1 at all. Install the "
                    + "full Gyan build rather than the essentials one.");
                return false;
            }
            if (!nv)
            {
                Warn("no GPU encoder in this build; everything will encode "
                     + "on the CPU.");
            }
            return true;
        }

        private bool StepMkvToolNix()
        {
            // Keep an mkvmerge of major version 104 or later. Otherwise fetch
            // 104.0 from mkvtoolnix.download (winget has only 103, which has
            // an MP4 bug). winget is the fallback when none was found.
            string mk = FindMkvmerge();
            if (mk.Length == 0 || MkvMajor(mk) < 104)
            {
                if (InstallMkvToolNix104())
                {
                    RefreshPath();
                    mk = FindMkvmerge();
                    // An older copy earlier on PATH must not hide the new one.
                    string fresh = "C:\\Program Files\\MKVToolNix\\mkvmerge.exe";
                    if ((mk.Length == 0 || MkvMajor(mk) < 104)
                        && File.Exists(fresh))
                    {
                        if (mk.Length > 0)
                        {
                            Warn("an older mkvmerge comes first: " + mk);
                        }
                        mk = fresh;
                    }
                }
                else if (mk.Length > 0)
                {
                    Warn("keeping the older MKVToolNix already installed; "
                         + "104.0 could not be installed.");
                }
            }
            if (mk.Length == 0)
            {
                string winget = Which("winget");
                if (winget.Length == 0)
                {
                    Log("  ! winget not available; install MKVToolNix by "
                        + "hand.");
                    return false;
                }
                Log("  installing MKVToolNix");
                RunCapture(winget, "install --id MoritzBunkus.MKVToolNix -e "
                           + "--accept-source-agreements "
                           + "--accept-package-agreements "
                           + "--disable-interactivity", null, 1800);
                RefreshPath();
                mk = FindMkvmerge();
            }
            if (mk.Length == 0)
            {
                Log("  ! mkvmerge not found. The pipeline needs it to "
                    + "assemble finished files.");
                return false;
            }
            Log("  " + CaptureOne(mk, "--version", 60));
            return true;
        }

        // Major version from "mkvmerge v104.0 (...)", or 0 when unreadable.
        private int MkvMajor(string mk)
        {
            Match m = Regex.Match(CaptureOne(mk, "--version", 60),
                                  "mkvmerge v(\\d+)");
            return m.Success ? int.Parse(m.Groups[1].Value,
                                         CultureInfo.InvariantCulture) : 0;
        }

        // Downloads the 104.0 setup, checks its SHA-256 and runs it silently
        // with an elevation prompt. false on any failure.
        private bool InstallMkvToolNix104()
        {
            string setup = Path.Combine(Path.GetTempPath(),
                                        "mkvtoolnix-64-bit-104.0-setup.exe");
            if (!Download("https://mkvtoolnix.download/windows/releases/104.0/"
                          + "mkvtoolnix-64-bit-104.0-setup.exe", setup,
                          "MKVToolNix 104.0"))
            {
                Warn("could not download MKVToolNix 104.0.");
                return false;
            }
            if (!HashMatches(setup, "73d02b2f3ab8f1a7975ef7e8f4cb7837ed9f26e5"
                                    + "7b6f27a0242df00fa0378487"))
            {
                Warn("the MKVToolNix download failed its SHA-256 check.");
                TryDelete(setup);
                return false;
            }
            try
            {
                Log("  installing MKVToolNix 104.0 (Windows will ask for "
                    + "permission)");
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = setup;
                psi.Arguments = "/S";
                psi.UseShellExecute = true;
                psi.Verb = "runas";
                Process p = Process.Start(psi);
                if (!p.WaitForExit(1800 * 1000))
                {
                    Warn("the MKVToolNix setup did not finish in time.");
                    return false;
                }
                if (p.ExitCode != 0)
                {
                    Warn("the MKVToolNix setup returned " + p.ExitCode);
                    return false;
                }
            }
            catch (Exception ex)
            {
                Warn("could not run the MKVToolNix setup: " + ex.Message);
                return false;
            }
            TryDelete(setup);
            return true;
        }

        // True when the file's SHA-256 equals the given lower-case hex.
        private bool HashMatches(string path, string expected)
        {
            try
            {
                using (FileStream fs = File.OpenRead(path))
                using (System.Security.Cryptography.SHA256 sha =
                       System.Security.Cryptography.SHA256.Create())
                {
                    string got = BitConverter.ToString(sha.ComputeHash(fs))
                        .Replace("-", "").ToLowerInvariant();
                    return got == expected;
                }
            }
            catch (Exception ex)
            {
                Warn("could not hash " + path + ": " + ex.Message);
                return false;
            }
        }

        // PATH first, then the 64-bit and 32-bit Program Files folders,
        // for when PATH does not list MKVToolNix.
        private string FindMkvmerge()
        {
            string mk = Which("mkvmerge");
            if (mk.Length > 0)
            {
                return mk;
            }
            string[] c = new string[] {
                "C:\\Program Files\\MKVToolNix\\mkvmerge.exe",
                "C:\\Program Files (x86)\\MKVToolNix\\mkvmerge.exe"
            };
            foreach (string p in c)
            {
                if (File.Exists(p))
                {
                    return p;
                }
            }
            return "";
        }

        // Steps 8 to 10, downloads: dovi_tool, Real-ESRGAN and the whisper
        // model.
        private bool StepDoviTool()
        {
            // dovi_tool lives in C:\ProgramData\dovi_tool. One already there
            // is kept unless it reports a version below 2.3.4; then a copy
            // is set aside and 2.3.4 is fetched over it.
            string dir = "C:\\ProgramData\\dovi_tool";
            string exe = Path.Combine(dir, "dovi_tool.exe");
            if (!File.Exists(exe))
            {
                Log("  dovi_tool removes Dolby Vision metadata so those files "
                    + "can be encoded. Without it they are skipped.");
                return FetchDoviTool(dir);
            }
            string have = CaptureOne(exe, "--version", 30);
            Log("  already present: " + have);
            Match v = Regex.Match(have, "dovi_tool (\\d+\\.\\d+\\.\\d+)");
            if (!v.Success
                || new Version(v.Groups[1].Value) >= new Version("2.3.4"))
            {
                return true;
            }
            string backup = Path.Combine(dir,
                "dovi_tool_" + v.Groups[1].Value + ".exe");
            File.Copy(exe, backup, true);
            Log("  updating; the old copy is kept as "
                + Path.GetFileName(backup));
            bool fetched = false;
            try
            {
                fetched = FetchDoviTool(dir);
            }
            catch (Exception ex)
            {
                Warn("dovi_tool update failed: " + ex.Message);
            }
            if (!fetched)
            {
                File.Copy(backup, exe, true);
                Warn("keeping dovi_tool " + v.Groups[1].Value);
            }
            return true;
        }

        // Downloads the pinned 2.3.4 Windows zip, checks its SHA-256, unpacks
        // it into dir and copies the exe to the top if it was nested.
        private bool FetchDoviTool(string dir)
        {
            string url = "https://github.com/quietvoid/dovi_tool/releases/"
                       + "download/2.3.4/"
                       + "dovi_tool-2.3.4-x86_64-pc-windows-msvc.zip";
            string zip = Path.Combine(Path.GetTempPath(), "dovi_tool.zip");
            if (!Download(url, zip, "dovi_tool"))
            {
                return false;
            }
            if (!HashMatches(zip, "0d9733d311dfe49f9dca0c350f7e6d978182673d33"
                                  + "3c6f07f7365daf9e6c81eb"))
            {
                Warn("the dovi_tool download failed its SHA-256 check.");
                TryDelete(zip);
                return false;
            }
            Directory.CreateDirectory(dir);
            if (!Unzip(zip, dir))
            {
                return false;
            }
            TryDelete(zip);
            string exe = FindFileBelow(dir, "dovi_tool.exe");
            if (exe.Length == 0)
            {
                Warn("the archive did not contain dovi_tool.exe");
                return false;
            }
            if (!string.Equals(exe, Path.Combine(dir, "dovi_tool.exe"),
                               StringComparison.OrdinalIgnoreCase))
            {
                File.Copy(exe, Path.Combine(dir, "dovi_tool.exe"), true);
            }
            Log("  installed: " + CaptureOne(Path.Combine(dir,
                "dovi_tool.exe"), "--version", 30));
            return true;
        }

        private bool StepRealesrgan()
        {
            if (!_upscaler.Checked)
            {
                Log("  skipped by choice. Files below 1080 lines will be "
                    + "scaled up with lanczos instead of the AI model.");
                return true;
            }
            string dir = "C:\\ProgramData\\realesrgan";
            string exe = Path.Combine(dir, "realesrgan-ncnn-vulkan.exe");
            if (File.Exists(exe))
            {
                Log("  already present");
                return true;
            }
            // Real-ESRGAN-ncnn-vulkan's own release zips have no models in
            // them at all, and without models every source under 1080 lines
            // failed. The bundle from the main Real-ESRGAN repo has models/,
            // it's the 45 MB asset, not the 2 MB one. The exe gets checked
            // after install, an exe with no models is worse than none.
            string url = GithubAssetAnyRelease(
                "xinntao/Real-ESRGAN", "ncnn-vulkan", "windows.zip");
            if (url.Length == 0)
            {
                Warn("could not find a Real-ESRGAN download.");
                return false;
            }
            string zip = Path.Combine(Path.GetTempPath(), "realesrgan.zip");
            if (!Download(url, zip, "Real-ESRGAN"))
            {
                return false;
            }
            Directory.CreateDirectory(dir);
            if (!Unzip(zip, dir))
            {
                return false;
            }
            TryDelete(zip);
            string found = FindFileBelow(dir, "realesrgan-ncnn-vulkan.exe");
            if (found.Length == 0)
            {
                Warn("the archive did not contain the upscaler.");
                return false;
            }
            if (!string.Equals(found, exe, StringComparison.OrdinalIgnoreCase))
            {
                string srcDir = Path.GetDirectoryName(found);
                foreach (string f in Directory.GetFiles(srcDir))
                {
                    File.Copy(f, Path.Combine(dir, Path.GetFileName(f)), true);
                }
                string models = Path.Combine(srcDir, "models");
                if (Directory.Exists(models))
                {
                    CopyTree(models, Path.Combine(dir, "models"));
                }
            }
            if (!File.Exists(exe))
            {
                Warn("the archive did not yield the upscaler executable.");
                return false;
            }
            string mdir = Path.Combine(dir, "models");
            int modelCount = 0;
            if (Directory.Exists(mdir))
            {
                modelCount = Directory.GetFiles(mdir, "*.param").Length;
            }
            Log("  installed to " + dir);
            Log("  model files present: " + modelCount);
            if (modelCount == 0)
            {
                Warn("the upscaler installed WITHOUT any models. Sources "
                     + "below 1080 lines will be scaled up with lanczos "
                     + "instead of the AI model - which works, and is what "
                     + "the pipeline falls back to on its own.");
                return false;
            }
            return true;
        }

        // Whisper model. Anything under 1 GB counts as a cut-off download and
        // gets fetched again.
        private bool StepWhisper()
        {
            if (!_whisper.Checked)
            {
                Log("  skipped by choice. Files with no subtitle track will "
                    + "simply not get generated subtitles.");
                return true;
            }
            string dir = "C:\\ProgramData\\whisper";
            string model = Path.Combine(dir, "ggml-large-v3-turbo.bin");
            if (File.Exists(model))
            {
                FileInfo fi = new FileInfo(model);
                if (fi.Length > 1000000000L)
                {
                    Log(string.Format("  already present ({0:N2} GB)",
                                      fi.Length / 1073741824.0));
                    return true;
                }
                Log("  the existing model looks truncated; fetching it again");
                TryDelete(model);
            }
            Directory.CreateDirectory(dir);
            string url = "https://huggingface.co/ggerganov/whisper.cpp/"
                       + "resolve/main/ggml-large-v3-turbo.bin";
            Log("  about 1.6 GB, downloaded once. This is the slow step.");
            if (!Download(url, model, "whisper model"))
            {
                return false;
            }
            FileInfo got = new FileInfo(model);
            if (got.Length < 1000000000L)
            {
                Warn("the download looks truncated; removing it.");
                TryDelete(model);
                return false;
            }
            Log(string.Format("  installed ({0:N2} GB)",
                              got.Length / 1073741824.0));
            return true;
        }

        // GitHub release lookups. "latest" isn't always the release with the
        // asset, so the any-release search walks them newest first. Regex, not
        // a JSON parser, .NET Framework has nothing built in.
        private string GithubAssetAnyRelease(string repo, string contains,
                                             string endsWith)
        {
            try
            {
                string json = HttpGet("https://api.github.com/repos/" + repo
                                      + "/releases?per_page=100");
                if (json.Length == 0)
                {
                    return "";
                }
                MatchCollection ms = Regex.Matches(json,
                    "\"browser_download_url\"\\s*:\\s*\"([^\"]+)\"");
                foreach (Match m in ms)
                {
                    string u = m.Groups[1].Value;
                    if (u.IndexOf(contains,
                            StringComparison.OrdinalIgnoreCase) >= 0
                        && u.EndsWith(endsWith,
                            StringComparison.OrdinalIgnoreCase))
                    {
                        return u;
                    }
                }
            }
            catch (Exception ex)
            {
                Warn("GitHub lookup failed: " + ex.Message);
            }
            return "";
        }

        // A page as text, with a 60 second timeout. Any failure warns and
        // gives "".
        private string HttpGet(string url)
        {
            try
            {
                HttpWebRequest r = (HttpWebRequest)WebRequest.Create(url);
                r.UserAgent = "AV1PipelineSetup/" + PipelineVersion;
                r.Timeout = 60000;
                using (WebResponse resp = r.GetResponse())
                using (StreamReader sr = new StreamReader(
                    resp.GetResponseStream()))
                {
                    return sr.ReadToEnd();
                }
            }
            catch (Exception ex)
            {
                Warn("could not reach " + url + ": " + ex.Message);
                return "";
            }
        }

        // Downloads stream in 1 MB blocks with progress in the log. A failed
        // one deletes its partial file. Unzip refuses any entry that would
        // land outside the target folder.
        private bool Download(string url, string dest, string label)
        {
            long promised = 0, received = 0;    // a cut-off file is refused
            Log("  downloading " + label);
            Log("    from " + url);
            try
            {
                HttpWebRequest r = (HttpWebRequest)WebRequest.Create(url);
                r.UserAgent = "AV1PipelineSetup/" + PipelineVersion;
                r.Timeout = 120000;
                r.ReadWriteTimeout = 300000;
                using (WebResponse resp = r.GetResponse())
                using (Stream src = resp.GetResponseStream())
                using (FileStream fs = new FileStream(dest, FileMode.Create,
                    FileAccess.Write, FileShare.None, 1 << 20))
                {
                    long total = resp.ContentLength;
                    promised = total;
                    byte[] buf = new byte[1 << 20];
                    long done = 0;
                    int lastPct = -1;
                    DateTime started = DateTime.UtcNow;
                    int n;
                    while ((n = src.Read(buf, 0, buf.Length)) > 0)
                    {
                        fs.Write(buf, 0, n);
                        done += n;
                        received = done;
                        if (total > 0)
                        {
                            int pct = (int)(100L * done / total);
                            if (pct >= lastPct + 5)
                            {
                                lastPct = pct;
                                double secs = (DateTime.UtcNow - started)
                                    .TotalSeconds;
                                double mbs = secs > 0.1
                                    ? (done / 1048576.0) / secs : 0.0;
                                Log(string.Format(
                                    "    {0,3}%  {1,7:N1} MB of {2,7:N1} MB"
                                    + "  {3,6:N1} MB/s", pct,
                                    done / 1048576.0, total / 1048576.0, mbs));
                            }
                        }
                    }
                }
                if (promised > 0 && received != promised)
                {
                    Warn("the download stopped early (" + received + " of "
                         + promised + " bytes).");
                    TryDelete(dest);
                    return false;
                }
                return true;
            }
            catch (Exception ex)
            {
                Warn("download failed: " + ex.Message);
                TryDelete(dest);
                return false;
            }
        }

        private bool Unzip(string zip, string dir)
        {
            try
            {
                Log("  extracting");
                using (ZipArchive a = ZipFile.OpenRead(zip))
                {
                    foreach (ZipArchiveEntry e in a.Entries)
                    {
                        if (e.Length == 0 && e.Name.Length == 0)
                        {
                            continue;
                        }
                        string target = Path.GetFullPath(
                            Path.Combine(dir, e.FullName));
                        if (!target.StartsWith(Path.GetFullPath(dir),
                                StringComparison.OrdinalIgnoreCase))
                        {
                            Warn("archive entry skipped: " + e.FullName);
                            continue;
                        }
                        Directory.CreateDirectory(
                            Path.GetDirectoryName(target));
                        e.ExtractToFile(target, true);
                    }
                }
                return true;
            }
            catch (Exception ex)
            {
                Warn("could not extract: " + ex.Message);
                return false;
            }
        }

        private static void CopyTree(string src, string dst)
        {
            Directory.CreateDirectory(dst);
            foreach (string f in Directory.GetFiles(src))
            {
                File.Copy(f, Path.Combine(dst, Path.GetFileName(f)), true);
            }
            foreach (string d in Directory.GetDirectories(src))
            {
                CopyTree(d, Path.Combine(dst, Path.GetFileName(d)));
            }
        }

        private static string FindFileBelow(string dir, string name)
        {
            try
            {
                string[] hits = Directory.GetFiles(dir, name,
                                                   SearchOption.AllDirectories);
                if (hits.Length > 0)
                {
                    return hits[0];
                }
            }
            catch (Exception) { }
            return "";
        }

        private static void TryDelete(string p)
        {
            try
            {
                if (File.Exists(p))
                {
                    File.Delete(p);
                }
            }
            catch (Exception) { }
        }

        // Step 11, the config. Starts from the embedded template.
        private bool StepConfig()
        {
            byte[] raw = ReadResource(ConfigResource);
            if (raw == null)
            {
                Log("  ! the config template is missing from this installer.");
                return false;
            }
            string text = Encoding.UTF8.GetString(raw);
            List<string> lines = new List<string>(
                text.Replace("\r\n", "\n").Split('\n'));

            string inDir = _input.Text.Trim();
            string outDir = _output.Text.Trim();
            Directory.CreateDirectory(inDir);
            Directory.CreateDirectory(outDir);

            SetKey(lines, "src", inDir);
            SetKey(lines, "dst", outDir);

            // encoder is auto on a machine we don't know. The dev machine's
            // config said nvenc, which aborts the run if NVENC won't start,
            // and an RTX 30 card can't encode AV1 at all. The next step swaps
            // in the right value for the card. sr_tmp_dir blank means pick the
            // fastest local disk with room (0.289).
            SetKey(lines, "encoder", "auto");

            SetKey(lines, "sr_tmp_dir", "");
            SetKey(lines, "scratch_auto", "1");

            // The TMDB key never ships in the installer. An empty box means
            // keep the key that's already here, an in-place reinstall used to
            // wipe it and every batch after that kept its source names with no
            // warning (0.285).
            string key = _tmdb.Text.Trim();
            string cfgOld = Path.Combine(_installRoot,
                                         "av1_pipeline_config.txt");
            bool keptKey = false;
            if (key.Length == 0 && File.Exists(cfgOld))
            {
                string old = ReadKeyValue(cfgOld, "tmdb_api_key");
                if (old.Length > 0)
                {
                    key = old;
                    keptKey = true;
                }
            }
            SetKey(lines, "tmdb_api_key", key);

            SetKey(lines, "whisper_model_dir", "C:\\ProgramData\\whisper");
            SetKey(lines, "ffmpeg_dir", "");
            SetKey(lines, "log_dir", "");

            string cfg = Path.Combine(_installRoot,
                                      "av1_pipeline_config.txt");
            File.WriteAllText(cfg, string.Join("\r\n", lines.ToArray()),
                              new UTF8Encoding(false));
            Log("  wrote " + cfg);
            Log("  source      : " + inDir);
            Log("  destination : " + outDir);
            Log("  encoder     : auto for now; the next step sets it for "
                + "this card");
            Log("  scratch     : chosen automatically at run time, and "
                + "removed when the run ends");
            if (keptKey)
            {
                Log("  TMDB key    : kept the one already in the config");
            }
            else if (key.Length == 0)
            {
                Warn("No TMDB key: finished files will keep their source "
                     + "file names (no lookup, no renaming). Add one later "
                     + "as tmdb_api_key in av1_pipeline_config.txt.");
            }
            return true;
        }

        private static string ReadKeyValue(string path, string key)
        {
            try
            {
                Regex re = new Regex("^\\s*" + Regex.Escape(key)
                                     + "\\s*=\\s*(.*)$");
                foreach (string raw in File.ReadAllLines(path))
                {
                    string line = raw;
                    int hash = line.IndexOf('#');
                    if (hash >= 0)
                    {
                        line = line.Substring(0, hash);
                    }
                    Match m = re.Match(line);
                    if (m.Success)
                    {
                        return m.Groups[1].Value.Trim();
                    }
                }
            }
            catch (Exception)
            {
            }
            return "";
        }

        private static void SetKey(List<string> lines, string key,
                                   string value)
        {
            Regex re = new Regex("^\\s*" + Regex.Escape(key) + "\\s*=");
            for (int i = 0; i < lines.Count; i++)
            {
                if (re.IsMatch(lines[i]))
                {
                    lines[i] = key + " = " + value;
                    return;
                }
            }
            lines.Add(key + " = " + value);
        }

        // Step 12, settings for this card (0.312). av1_hardware.py reads the
        // card and writes its row into the config. If it fails the config
        // stays auto/auto/80, which runs on anything.
        private bool StepHardware()
        {
            if (_python.Length == 0)
            {
                Warn("no Python, so the settings were not matched to the "
                     + "card. Run av1_hardware.py --apply later.");
                return false;
            }
            string script = Path.Combine(_installRoot, "av1_hardware.py");
            // No trailing backslash, \" would escape the closing quote.
            string root = _installRoot.TrimEnd('\\');
            int rc = RunCapture(_python, "\"" + script + "\" --apply \""
                                + root + "\"", _installRoot, 120);
            if (rc != 0)
            {
                Warn("the hardware check did not finish (exit " + rc + "). "
                     + "The config keeps encoder = auto, which works on "
                     + "every card. On an RTX 40 card also set "
                     + "sr_backend = cuda, or the upscaler falls back to "
                     + "the old ncnn binary.");
                return false;
            }
            return true;
        }

        // Step 13, desktop shortcut through WScript.Shell late binding, no
        // reference assembly needed.
        private bool StepShortcuts()
        {
            if (!_shortcut.Checked)
            {
                Log("  skipped by choice");
                return true;
            }
            string desktop = Environment.GetFolderPath(
                Environment.SpecialFolder.DesktopDirectory);
            string link = Path.Combine(desktop, "AV1 Pipeline.lnk");
            string target = Path.Combine(_installRoot, "AV1 Pipeline.cmd");
            try
            {
                Type t = Type.GetTypeFromProgID("WScript.Shell");
                if (t == null)
                {
                    Warn("Windows Script Host is not available; no shortcut.");
                    return false;
                }
                object shell = Activator.CreateInstance(t);
                object sc = t.InvokeMember("CreateShortcut",
                    System.Reflection.BindingFlags.InvokeMethod, null, shell,
                    new object[] { link });
                Type st = sc.GetType();
                st.InvokeMember("TargetPath",
                    System.Reflection.BindingFlags.SetProperty, null, sc,
                    new object[] { target });
                st.InvokeMember("WorkingDirectory",
                    System.Reflection.BindingFlags.SetProperty, null, sc,
                    new object[] { _installRoot });
                st.InvokeMember("Description",
                    System.Reflection.BindingFlags.SetProperty, null, sc,
                    new object[] { "AV1 batch re-encoder" });
                st.InvokeMember("Save",
                    System.Reflection.BindingFlags.InvokeMethod, null, sc,
                    new object[] { });
                Log("  desktop shortcut created");
                return true;
            }
            catch (Exception ex)
            {
                Warn("could not create the shortcut: " + ex.Message);
                return false;
            }
        }

        // Step 14, run the installed pipeline's --selftest. Any non-zero exit
        // fails the install.
        private bool StepVerify()
        {
            Log("  running the pipeline's own self test - 118 checks, no "
                + "media and no GPU needed");
            string script = Path.Combine(_installRoot,
                                         "av1_pipeline_v0_1.py");
            int rc = RunCapture(_python, "\"" + script + "\" --selftest",
                                _installRoot, 900);
            if (rc != 0)
            {
                Log("  ! the self test did not pass (exit " + rc + ").");
                Log("  ! The lines above name the check that failed.");
                return false;
            }
            Log("  self test passed");
            Log("");
            Log("  The pipeline decides which encoder to use by running a "
                + "real one-second encode when it first starts, so the very "
                + "first run will report what this machine can do.");
            return true;
        }
    }

    public static class Program
    {
        [STAThread]
        public static void Main()
        {
            // GitHub and Hugging Face refuse anything under TLS 1.2, and .NET
            // 4 on an unpatched box still defaults to 1.0. Every download
            // failed with a bare "connection closed" before this.
            try
            {
                ServicePointManager.SecurityProtocol =
                    (SecurityProtocolType)3072 | (SecurityProtocolType)12288;
            }
            catch (Exception) { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm());
        }
    }
}

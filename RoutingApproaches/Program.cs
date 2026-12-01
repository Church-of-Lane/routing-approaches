using System.Text.RegularExpressions;
using Python.Runtime;
using RoutingApproaches;
using Lane.Core.Messages;
using Lane.Core.Models;

const string laneUrl = "ws://204.168.211.4:5070";

// The name the approaches score messages against, i.e. Lane's display name in the transcript.
string botName = IrcName(Environment.GetEnvironmentVariable("ROUTING_BOT_NAME") ?? "Lane");

// Run from the project directory (as `dotnet run` does), so the Python folder sits beside us.
string pythonDir   = Path.GetFullPath(Environment.GetEnvironmentVariable("ROUTING_PYTHON_DIR") ?? "Python");
// Only for the ML approach. Defaults to the weights ml_train.py writes (weights/ml.weights.h5).
string? weightsPath = Environment.GetEnvironmentVariable("ROUTING_WEIGHTS") is { Length: > 0 } weights ? Path.GetFullPath(weights) : null;
string venvDir     = Path.Combine(pythonDir, ".venv");

// The approach to start with: `dotnet run -- llm`, or ROUTING_APPROACH=llm. Type another one's name while running to switch.
string approach = (args.FirstOrDefault() ?? Environment.GetEnvironmentVariable("ROUTING_APPROACH") ?? "ml").Trim().ToLowerInvariant();

ConfigurePythonRuntime(venvDir);
PythonEngine.Initialize();

PyObject       loadApproach;
HashSet<string> approachNames;

// Each approach is loaded the first time it's used, then kept. Only touched while holding the GIL,
// which is what keeps it (and `approach`) consistent between requests and switches.
Dictionary<string, PyObject> scorers = [];

using (Py.GIL())
{
    dynamic sys = Py.Import("sys");

    // The venv's packages (keras, numpy, ollama, ...) have to win over anything installed globally,
    // and the Python files import their siblings (util, symbolic, ...) as top level modules.
    foreach (string sitePackages in Directory.GetDirectories(Path.Combine(venvDir, "lib"), "site-packages", SearchOption.AllDirectories))
        sys.path.insert(0, sitePackages);

    sys.path.insert(0, pythonDir);

    PyObject approaches = Py.Import("approaches");

    loadApproach  = approaches.GetAttr("load");
    approachNames = [.. approaches.GetAttr("APPROACHES").As<string[]>()];

    // Load the first approach up front, so a broken setup fails before connecting.
    if (approachNames.Contains(approach))
        Scorer(approach);
}

// Initialize leaves the GIL held by this thread; release it so requests on other threads can take it.
// (Also before any early return: exiting while this thread holds the GIL hangs.)
PythonEngine.BeginAllowThreads();

if (!approachNames.Contains(approach))
{
    Console.Error.WriteLine($"Unknown approach '{approach}', expected one of: {string.Join(", ", approachNames)}");
    return 1;
}

Console.WriteLine($"Routing with {approach}. Type {string.Join(", ", approachNames)} to switch.");

_ = Task.Run(ReadSwitches);

Task<float> Inference(ModelRequest request, CancellationToken cancellationToken) => Task.Run(() =>
{
    List<string> lines = [.. ParseTranscript(request.System), .. Incoming(request.Messages)];

    // Lane never routes to itself, and the approaches expect the last line to have a speaker.
    Match speaker = lines.Count > 0 ? Regex.Match(lines[^1], @"^\[\d{2}:\d{2}\] <([^<>\s]+)>") : Match.Empty;
    if (!speaker.Success || speaker.Groups[1].Value == botName)
        return 0f;

    cancellationToken.ThrowIfCancellationRequested();

    using (Py.GIL())
    {
        using PyList chat = new();

        foreach (string line in lines)
        {
            using PyString pyLine = new(line);
            chat.Append(pyLine);
        }

        using PyObject score = Scorer(approach).Invoke(chat, botName.ToPython());

        return Math.Clamp(score.As<float>(), 0f, 1f);
    }
}, cancellationToken);

await Node.Connect(Inference, laneUrl);
return 0;

// No PythonEngine.Shutdown() here: after the await we are on a thread pool thread rather than
// the one that initialized Python, and shutting down from there deadlocks. Exiting is enough.

// The scorer for an approach, loading it if this is its first use. Call with the GIL held.
PyObject Scorer(string name)
{
    if (!scorers.TryGetValue(name, out PyObject? scorer))
    {
        scorer = name == "ml" && weightsPath is not null
            ? loadApproach.Invoke(name.ToPython(), weightsPath.ToPython())
            : loadApproach.Invoke(name.ToPython());

        scorers[name] = scorer;
    }

    return scorer;
}

// Switches approach whenever one's name is typed into the console. Requests wait while a new one loads.
void ReadSwitches()
{
    while (Console.ReadLine() is { } input)
    {
        string name = input.Trim().ToLowerInvariant();
        if (name.Length == 0) continue;

        if (!approachNames.Contains(name))
        {
            Console.WriteLine($"Unknown approach '{name}', expected one of: {string.Join(", ", approachNames)} (currently {approach})");
            continue;
        }

        using (Py.GIL())
        {
            try
            {
                Scorer(name);
                approach = name;
                Console.WriteLine($"Routing with {approach}");
            }
            catch (PythonException e)
            {
                Console.WriteLine($"Couldn't load {name}, still routing with {approach}: {e.Message}");
            }
        }
    }
}

// The approaches read IRC lines ("[HH:MM] <user> message"), where a nick has no whitespace or angle brackets.
static string IrcName(string name) => Regex.Replace(name.Trim(), @"[\s<>]+", "_");

static string IrcLine(string time, string author, string text) => $"[{time}] <{IrcName(author)}> {text}";

// Lane puts the conversation so far into the system prompt, as lines of
// "[yyyy/MM/dd HH:mm:ss] Name: text" separated by blank lines, inside <transcript> tags.
static IEnumerable<string> ParseTranscript(IEnumerable<PromptBlock> system)
{
    foreach (PromptBlock block in system)
    {
        Match transcript = Regex.Match(block.Text, @"<transcript>(.*?)</transcript>", RegexOptions.Singleline);
        if (!transcript.Success) continue;

        MatchCollection entries = Regex.Matches(
            transcript.Groups[1].Value,
            @"^\[\d{4}/\d{2}/\d{2} (?<time>\d{2}:\d{2}):\d{2}[^\]]*\] (?<author>.+?): (?<text>.*?)(?=^\[\d{4}/\d{2}/\d{2} |\z)",
            RegexOptions.Singleline | RegexOptions.Multiline
        );

        foreach (Match entry in entries)
        {
            string author = entry.Groups["author"].Value;

            // Lane's own inner monologue, not something said in the chat.
            if (author.EndsWith(" thinks")) continue;

            string text = entry.Groups["text"].Value.Trim().ReplaceLineEndings(" ");
            if (text.Length > 0)
                yield return IrcLine(entry.Groups["time"].Value, author, text);
        }
    }
}

// The messages that just arrived, and that are being routed (the last one especially.)
static IEnumerable<string> Incoming(IEnumerable<LaneMessage> messages)
{
    string now = DateTime.Now.ToString("HH:mm");

    foreach (LaneMessage message in messages)
    {
        string text = message.TextContent.Trim().ReplaceLineEndings(" ");
        if (text.Length > 0)
            yield return IrcLine(now, message.Author.DisplayName, text);
    }
}

// Points pythonnet at the interpreter the venv was made from, unless PYTHONNET_PYDLL says otherwise.
static void ConfigurePythonRuntime(string venvDir)
{
    if (Environment.GetEnvironmentVariable("PYTHONNET_PYDLL") is { Length: > 0 } dll)
    {
        Runtime.PythonDLL = dll;
        return;
    }

    Dictionary<string, string> config = File.ReadAllLines(Path.Combine(venvDir, "pyvenv.cfg"))
        .Select (line => line.Split('=', 2))
        .Where  (parts => parts.Length == 2)
        .ToDictionary(parts => parts[0].Trim(), parts => parts[1].Trim());

    string[] version = config["version_info"].Split('.');
    string   home    = config["home"]; // the interpreter's bin directory

    string   prefix  = Path.GetFullPath(Path.Combine(home, ".."));

    Runtime.PythonDLL = Path.Combine(prefix, "lib", $"libpython{version[0]}.{version[1]}.dylib");

    // uv's standalone builds are compiled with a "/install" prefix, so an embedded interpreter
    // can't find its standard library (no module named 'encodings') unless told where it lives.
    PythonEngine.PythonHome = prefix;
}

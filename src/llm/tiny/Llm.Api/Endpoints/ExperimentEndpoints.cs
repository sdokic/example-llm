using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Model;

namespace Llm.Api.Endpoints;

public static class ExperimentEndpoints
{
    public const int MaxModifications = RequestLimits.MaxModifications;
    public const string AblateHead = "ablateHead";
    public const string EditWeight = "editWeight";
    public const string SwapToken = "swapToken";

    public static void MapExperimentEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/api/experiment", (ExperimentRequest request, ModelService m, CancellationToken cancellationToken) =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                var errors = new Dictionary<string, string[]>();
                var text = Validate(request, m, errors, out var ablated, out var edits, out var swaps);
                if (errors.Count > 0)
                {
                    return Validation.Problems(errors);
                }

                // The loaded model is never changed: the modified run uses a copy of the weights and per-call options.
                var baselineTokens = m.Tokenizer.Encode(text!);
                var chars = text!.ToCharArray();
                foreach (var (position, character) in swaps)
                {
                    chars[position] = character;
                }

                cancellationToken.ThrowIfCancellationRequested();
                var modifiedWeights = m.Weights;
                foreach (var (tensor, index, value) in edits)
                {
                    modifiedWeights = modifiedWeights.WithValue(tensor, index, value);
                }

                var modifiedTokens = m.Tokenizer.Encode(new string(chars));
                var options = new ForwardOptions { AblatedHeads = ablated };
                var baseline = TracedForward.Run(m, m.Transformer, baselineTokens, cancellationToken: cancellationToken);
                var modified = TracedForward.Run(m, new Transformer(modifiedWeights), modifiedTokens, options, cancellationToken);
                return Results.Ok(new ExperimentResponse(baseline, modified));
            })
            .WithName("Experiment")
            .WithSummary("Runs the text on the model and on a temporary modified copy (ablate a head, edit one weight, swap one character) and returns both.")
            .Produces<ExperimentResponse>()
            .ProducesValidationProblem();
    }

    /// <summary>Checks the whole request and collects every problem, keyed by field (for example modifications[1].head).</summary>
    private static string? Validate(
        ExperimentRequest request,
        ModelService m,
        Dictionary<string, string[]> errors,
        out HashSet<int> ablated,
        out List<(string Tensor, int Index, float Value)> edits,
        out List<(int Position, char Character)> swaps)
    {
        ablated = [];
        edits = [];
        swaps = [];

        var text = request.Text;
        if (string.IsNullOrEmpty(text))
        {
            errors["text"] = ["Text must not be empty."];
        }
        else
        {
            var bad = m.Tokenizer.FindUnsupported(text);
            if (bad >= 0)
            {
                errors["text"] = [$"Character '{text[bad]}' at index {bad} is not in the vocabulary (a-z, space, period)."];
            }
            else if (text.Length > m.Config.ContextLength)
            {
                errors["text"] = [$"Text has {text.Length} characters but the context length is {m.Config.ContextLength}."];
            }
        }

        var mods = request.Modifications;
        if (mods is null || mods.Count == 0)
        {
            errors["modifications"] = ["At least one modification is needed."];
            return text;
        }

        if (mods.Count > MaxModifications)
        {
            errors["modifications"] = [$"At most {MaxModifications} modifications are allowed per request."];
            return text;
        }

        var editedKeys = new HashSet<(string, int)>();
        var swappedPositions = new HashSet<int>();
        for (var i = 0; i < mods.Count; i++)
        {
            var mod = mods[i];
            var field = $"modifications[{i}]";
            switch (mod?.Kind)
            {
                case AblateHead:
                    if (mod.Head is not { } head)
                    {
                        errors[$"{field}.head"] = ["Head is required."];
                    }
                    else if (head < 0 || head >= m.Config.Heads)
                    {
                        errors[$"{field}.head"] = [$"Head {head} does not exist; the model has {m.Config.Heads} heads (0 to {m.Config.Heads - 1})."];
                    }
                    else if (!ablated.Add(head))
                    {
                        errors[$"{field}.head"] = [$"Head {head} is already ablated by another modification."];
                    }

                    break;

                case EditWeight:
                    ValidateEdit(mod, field, m, errors, editedKeys, edits);
                    break;

                case SwapToken:
                    ValidateSwap(mod, field, text, m, errors, swappedPositions, swaps);
                    break;

                default:
                    errors[$"{field}.kind"] = [$"Kind must be {AblateHead}, {EditWeight} or {SwapToken}."];
                    break;
            }
        }

        return text;
    }

    private static void ValidateEdit(
        ModificationDto mod,
        string field,
        ModelService m,
        Dictionary<string, string[]> errors,
        HashSet<(string, int)> editedKeys,
        List<(string Tensor, int Index, float Value)> edits)
    {
        var info = m.Weights.Spec.Parameters.FirstOrDefault(p => p.Name == mod.Tensor);
        if (info is null)
        {
            errors[$"{field}.tensor"] = [$"Unknown tensor '{mod.Tensor}'. See /api/model for the tensor names."];
            return;
        }

        if (mod.Index is not { } index)
        {
            errors[$"{field}.index"] = ["Index is required."];
            return;
        }

        if (index < 0 || index >= info.Count)
        {
            errors[$"{field}.index"] = [$"Index {index} is outside tensor '{info.Name}', which has {info.Count} values (0 to {info.Count - 1})."];
            return;
        }

        if (mod.Value is not { } value || !float.IsFinite(value))
        {
            errors[$"{field}.value"] = ["Value is required and must be a finite number."];
            return;
        }

        if (!editedKeys.Add((info.Name, index)))
        {
            errors[$"{field}.index"] = [$"Value {index} of '{info.Name}' is already edited by another modification."];
            return;
        }

        edits.Add((info.Name, index, value));
    }

    private static void ValidateSwap(
        ModificationDto mod,
        string field,
        string? text,
        ModelService m,
        Dictionary<string, string[]> errors,
        HashSet<int> swappedPositions,
        List<(int Position, char Character)> swaps)
    {
        if (mod.Position is not { } position)
        {
            errors[$"{field}.position"] = ["Position is required."];
            return;
        }

        // Without usable text there is nothing to check the position against; the text error is already reported.
        if (text is { Length: > 0 } && (position < 0 || position >= text.Length))
        {
            errors[$"{field}.position"] = [$"Position {position} is outside the text, which has {text.Length} characters (0 to {text.Length - 1})."];
            return;
        }

        var character = mod.Character;
        if (character is null || character.Length != 1 || m.Tokenizer.FindUnsupported(character) >= 0)
        {
            errors[$"{field}.character"] = ["Character must be a single character from the vocabulary (a-z, space, period)."];
            return;
        }

        if (!swappedPositions.Add(position))
        {
            errors[$"{field}.position"] = [$"Position {position} is already swapped by another modification."];
            return;
        }

        swaps.Add((position, character[0]));
    }
}

using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Training;

namespace Llm.Api.Endpoints;

public static class BackwardEndpoints
{
    public static void MapBackwardEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/api/backward", (BackwardRequest request, ModelService m, CancellationToken cancellationToken) =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                var errors = new Dictionary<string, string[]>();
                var text = ValidateText(request.Text, m, errors);
                var nudge = ValidateNudge(request.Nudge, m, errors);
                if (errors.Count > 0)
                {
                    return Validation.Problems(errors);
                }

                // Everything runs on the loaded weights, which are never written; the nudge uses a temporary copy.
                var window = m.Tokenizer.Encode(text!);
                var inspection = Backward.Inspect(m.Weights, window, cancellationToken);

                NudgeResponse? nudgeResponse = null;
                if (nudge is { } n)
                {
                    var gradient = inspection.ParameterGradients[n.Tensor].Data[n.Index];
                    var result = Backward.Nudge(m.Weights, window, n.Tensor, n.Index, n.Step, gradient, cancellationToken);
                    nudgeResponse = new NudgeResponse(
                        result.Tensor, result.Index, result.RequestedStep, result.OldValue, result.NewValue, result.ActualDelta,
                        result.Gradient, result.LossBefore, result.LossAfter, result.PredictedChange, result.ActualChange);
                }

                cancellationToken.ThrowIfCancellationRequested();
                return Results.Ok(Map(m, text!, window, inspection, nudgeResponse));
            })
            .WithName("Backward")
            .WithSummary("Loss per position and the gradient of the mean loss for every intermediate value and parameter of one training window; optionally compares one weight change with its predicted effect.")
            .Produces<BackwardResponse>()
            .ProducesValidationProblem();
    }

    private static string? ValidateText(string? text, ModelService m, Dictionary<string, string[]> errors)
    {
        var min = RequestLimits.MinBackwardTextLength;
        var max = RequestLimits.MaxBackwardTextLength(m.Config.ContextLength);
        if (string.IsNullOrEmpty(text))
        {
            errors["text"] = ["Text must not be empty."];
            return null;
        }

        var bad = m.Tokenizer.FindUnsupported(text);
        if (bad >= 0)
        {
            errors["text"] = [$"Character '{text[bad]}' at index {bad} is not in the vocabulary (a-z, space, period)."];
            return null;
        }

        if (text.Length < min || text.Length > max)
        {
            errors["text"] = [$"Text has {text.Length} characters but a training window needs {min} to {max} (the context length of {m.Config.ContextLength} plus the final target)."];
            return null;
        }

        return text;
    }

    private static (string Tensor, int Index, float Step)? ValidateNudge(NudgeRequest? nudge, ModelService m, Dictionary<string, string[]> errors)
    {
        if (nudge is null)
        {
            return null;
        }

        var ok = true;
        var info = m.Weights.Spec.Parameters.FirstOrDefault(p => p.Name == nudge.Tensor);
        if (info is null)
        {
            errors["nudge.tensor"] = [$"Unknown tensor '{nudge.Tensor}'. See /api/model for the tensor names."];
            ok = false;
        }

        var index = 0;
        if (nudge.Index is not { } i)
        {
            errors["nudge.index"] = ["Index is required."];
            ok = false;
        }
        else
        {
            index = i;
            if (info is not null && (i < 0 || i >= info.Count))
            {
                errors["nudge.index"] = [$"Index {i} is outside tensor '{info.Name}', which has {info.Count} values (0 to {info.Count - 1})."];
                ok = false;
            }
        }

        var step = nudge.Step ?? RequestLimits.DefaultNudgeStep;
        if (!float.IsFinite(step) || step == 0f || Math.Abs(step) > RequestLimits.MaxNudgeStep)
        {
            errors["nudge.step"] = [$"Step must be a finite number other than 0, between -{RequestLimits.MaxNudgeStep} and {RequestLimits.MaxNudgeStep}."];
            ok = false;
        }

        return ok ? (info!.Name, index, step) : null;
    }

    /// <summary>Only maps Core results to the response; contains no model math.</summary>
    private static BackwardResponse Map(ModelService m, string text, int[] window, BackwardInspection inspection, NudgeResponse? nudge)
    {
        var vocabulary = inspection.TargetIndicators.Cols;
        var positions = inspection.Positions.Select(p => new BackwardPositionDto(
            p.Position,
            text[..(p.Position + 1)],
            p.Target,
            m.Tokenizer.TokenText(p.Target),
            p.TargetProbability,
            p.Loss,
            inspection.TargetIndicators.Data.AsSpan(p.Position * vocabulary, vocabulary).ToArray())).ToList();

        var forward = new ForwardResponse(
            inspection.Input,
            inspection.Input.Select(m.Tokenizer.TokenText).ToArray(),
            inspection.Forward.Entries.Select(e => TensorDto.From(e.Key, e.Value)).ToList());

        // Same names, shapes and order as the forward trace and /api/weights.
        var activationGradients = inspection.Forward.Entries
            .Select(e => TensorDto.From(e.Key, inspection.ActivationGradients[e.Key])).ToList();
        var parameterGradients = m.Weights.Spec.Parameters
            .Select(p => TensorDto.From(p.Name, inspection.ParameterGradients[p.Name])).ToList();

        return new BackwardResponse(
            window,
            window.Select(m.Tokenizer.TokenText).ToArray(),
            inspection.Targets,
            positions,
            inspection.MeanLoss,
            forward,
            activationGradients,
            parameterGradients,
            nudge);
    }
}

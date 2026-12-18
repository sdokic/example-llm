using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tensors;
using Llm.Core.Training;

namespace Llm.Tests.Training;

/// <summary>Case 055: recorded activation gradients, per-position loss and the nudge check.</summary>
public class BackwardInspectionTests
{
    private static readonly string[] Texts = ["the cat ", "a cat sat. a ", "the cat ran. a do"];

    public static TheoryData<string> Windows() => new(Texts);

    private static int[] Encode(string text) => TrainingFixtures.Tokenizer.Encode(text);

    [Theory]
    [MemberData(nameof(Windows))]
    public void Recording_does_not_change_loss_or_parameter_gradients_bit_for_bit(string text)
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode(text);

        var (loss, gradients) = Backward.LossAndGradients(weights, [window]);
        var inspection = Backward.Inspect(weights, window);

        Assert.Equal(BitConverter.SingleToInt32Bits(loss), BitConverter.SingleToInt32Bits(inspection.MeanLoss));
        foreach (var parameter in weights.Spec.Parameters)
        {
            var expected = gradients[parameter.Name].Data;
            var actual = inspection.ParameterGradients[parameter.Name].Data;
            Assert.True(
                expected.Select(BitConverter.SingleToInt32Bits).SequenceEqual(actual.Select(BitConverter.SingleToInt32Bits)),
                $"{parameter.Name} differs.");
        }
    }

    [Fact]
    public void Inspection_does_not_change_the_weights()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var before = weights.ToJson();
        Backward.Inspect(weights, Encode("the cat "));
        Assert.Equal(before, weights.ToJson());
    }

    [Theory]
    [MemberData(nameof(Windows))]
    public void Every_forward_entry_has_a_gradient_with_the_same_name_and_shape(string text)
    {
        var inspection = Backward.Inspect(TrainingFixtures.NoisyWeights(7), Encode(text));

        var forward = inspection.Forward.Entries.Select(e => e.Key).ToList();
        var recorded = inspection.ActivationGradients.Entries.Select(e => e.Key).ToList();
        Assert.Equal(forward.OrderBy(n => n, StringComparer.Ordinal), recorded.OrderBy(n => n, StringComparer.Ordinal));
        Assert.Equal(recorded.Count, recorded.Distinct().Count());
        foreach (var (name, tensor) in inspection.ActivationGradients.Entries)
        {
            Assert.True(tensor.SameShape(inspection.Forward[name]), $"{name} has a different shape.");
            Assert.All(tensor.Data, v => Assert.True(float.IsFinite(v), $"{name} has a non-finite gradient."));
        }
    }

    [Fact]
    public void Positions_hold_each_loss_and_their_mean_is_the_mean_loss()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ");
        var inspection = Backward.Inspect(weights, window);

        Assert.Equal(7, inspection.Positions.Count);
        Assert.Equal(window[..^1], inspection.Input);
        Assert.Equal(window[1..], inspection.Targets);
        var probabilities = inspection.Forward["probabilities"];
        foreach (var p in inspection.Positions)
        {
            Assert.Equal(window[p.Position + 1], p.Target);
            Assert.Equal(probabilities[p.Position, p.Target], p.TargetProbability);
            Assert.Equal(-Math.Log(p.TargetProbability), p.Loss, 5);
            Assert.Equal(1f, inspection.TargetIndicators[p.Position, p.Target]);
        }

        Assert.Equal(inspection.Positions.Average(p => p.Loss), inspection.MeanLoss, 5);
        Assert.Equal(inspection.Positions.Count, inspection.TargetIndicators.Data.Sum(), 6);
    }

    [Fact]
    public void Logit_gradient_is_probability_minus_target_divided_by_positions()
    {
        var inspection = Backward.Inspect(TrainingFixtures.NoisyWeights(7), Encode("the cat "));
        var probabilities = inspection.Forward["probabilities"];
        var dLogits = inspection.ActivationGradients["logits"];
        var n = inspection.Positions.Count;
        for (var i = 0; i < n; i++)
        {
            for (var j = 0; j < probabilities.Cols; j++)
            {
                var expected = (probabilities[i, j] - inspection.TargetIndicators[i, j]) / n;
                Assert.Equal(expected, dLogits[i, j], 6);
            }
        }
    }

    [Fact]
    public void Gradients_of_masked_scores_are_zero()
    {
        var inspection = Backward.Inspect(TrainingFixtures.NoisyWeights(7), Encode("the cat ran. a do"));
        foreach (var name in new[] { "scores", "masked_scores" })
        {
            for (var h = 0; h < ModelConfig.Default.Heads; h++)
            {
                var g = inspection.ActivationGradients[$"block0.attn.head{h}.{name}"];
                for (var i = 0; i < g.Rows; i++)
                {
                    for (var j = i + 1; j < g.Cols; j++)
                    {
                        Assert.Equal(0f, g[i, j]);
                    }
                }
            }
        }
    }

    [Fact]
    public void Residual_and_embedding_gradients_hold_every_incoming_path()
    {
        var inspection = Backward.Inspect(TrainingFixtures.NoisyWeights(7), Encode("the cat ran. a do"));
        var g = inspection.ActivationGradients;

        // resid1 feeds both the second LayerNorm and resid2; resid2 only feeds the final LayerNorm.
        Assert.NotEqual(g["block0.resid2"].Data, g["block0.resid1"].Data);
        Assert.Equal(g["block0.resid1"].Data, g["block0.attn.out"].Data);
        Assert.Equal(g["block0.resid2"].Data, g["block0.ffn.out"].Data);
        Assert.Equal(g["embedding_sum"].Data, g["tok_embedding"].Data);
        Assert.Equal(g["embedding_sum"].Data, g["pos_embedding"].Data);
    }

    [Fact]
    public void Token_table_gradient_collects_input_and_output_uses_including_repeated_characters()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ran. a do");
        var inspection = Backward.Inspect(weights, window);
        var g = inspection.ActivationGradients;

        var expected = TensorOps.MatMul(TensorOps.Transpose(g["logits"]), inspection.Forward["ln_f"]);
        for (var i = 0; i < inspection.Input.Length; i++)
        {
            for (var j = 0; j < weights.Config.DModel; j++)
            {
                expected[inspection.Input[i], j] += g["tok_embedding"][i, j];
            }
        }

        var actual = inspection.ParameterGradients[ParamNames.TokEmb];
        Assert.Equal(expected.Data.Length, actual.Data.Length);
        for (var i = 0; i < expected.Data.Length; i++)
        {
            Assert.Equal(expected.Data[i], actual.Data[i], 6);
        }

        // 't', 'a' and ' ' occur more than once in the input: their rows hold the sum over those positions.
        var repeated = inspection.Input.GroupBy(t => t).First(group => group.Count() > 1).Key;
        Assert.True(inspection.Input.Count(t => t == repeated) > 1);
    }

    public static TheoryData<string> ActivationNames()
    {
        var data = new TheoryData<string>();
        var trace = new ForwardTrace();
        new Transformer(TrainingFixtures.NoisyWeights(7)).Forward(Encode("the cat "), trace);
        foreach (var (name, _) in trace.Entries)
        {
            data.Add(name);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(ActivationNames))]
    public void Activation_gradient_matches_finite_differences_through_all_downstream_paths(string name)
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ran. a");
        var inspection = Backward.Inspect(weights, window);
        var analytic = inspection.ActivationGradients[name];
        var forward = inspection.Forward[name];
        var step = name == "probabilities" ? 1e-4f : 1e-2f;

        var failures = new List<string>();
        var meaningful = 0;
        foreach (var index in Sample(analytic.Length, StableSeed(name)))
        {
            if (!float.IsFinite(forward.Data[index]))
            {
                continue; // a masked score holds a negative-infinity sentinel and is never perturbed
            }

            if (name.EndsWith(".masked_scores", StringComparison.Ordinal) && analytic.Data[index] == 0f && IsMasked(forward, index))
            {
                continue;
            }

            var up = Perturbed(weights, inspection, name, index, step);
            var down = Perturbed(weights, inspection, name, index, -step);
            var numeric = (up - down) / (2.0 * step);
            var a = analytic.Data[index];
            var error = Math.Abs(a - numeric) / Math.Max(1e-8, Math.Abs(a) + Math.Abs(numeric));
            if (Math.Abs(a) > 1e-4)
            {
                meaningful++;
            }

            if (!(error < 1e-2) && !(Math.Abs(a - numeric) < 1e-5))
            {
                failures.Add($"{name}[{index}]: analytic {a:G6}, numeric {numeric:G6}, relative error {error:G3}");
            }
        }

        Assert.True(failures.Count == 0, "Gradient check failed:\n" + string.Join('\n', failures));
        Assert.True(meaningful > 0, $"{name}: no sampled element had a gradient above 1e-4, so the check proved nothing.");
    }

    [Fact]
    public void Mean_loss_is_not_changed_by_a_perturbation_of_nothing()
    {
        // Guards the reference evaluator: with no override it must reproduce the real forward pass exactly.
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ran. a");
        var inspection = Backward.Inspect(weights, window);
        var reference = ReferenceLoss(weights, inspection.Input, inspection.Targets, null, 0, 0);
        Assert.Equal(inspection.MeanLoss, reference, 5);
    }

    [Fact]
    public void Nudge_reports_prediction_and_actual_change_without_changing_the_weights()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var before = weights.ToJson();
        var window = Encode("the cat ");
        var inspection = Backward.Inspect(weights, window);
        var gradient = inspection.ParameterGradients[ParamNames.W1].Data[3];

        var nudge = Backward.Nudge(weights, window, ParamNames.W1, 3, -1e-3f, gradient);

        Assert.Equal(before, weights.ToJson());
        Assert.Equal(weights.Get(ParamNames.W1).Data[3], nudge.OldValue);
        Assert.Equal(nudge.OldValue + -1e-3f, nudge.NewValue);
        Assert.Equal(nudge.NewValue - nudge.OldValue, nudge.ActualDelta);
        Assert.Equal(inspection.MeanLoss, nudge.LossBefore, 5);
        Assert.Equal(nudge.LossAfter - nudge.LossBefore, nudge.ActualChange, 12);
        Assert.Equal((double)gradient * -1e-3f, nudge.PredictedChange, 12);
        Assert.True(Math.Abs(gradient) > 1e-3, "The fixture gradient is too small for a meaningful comparison.");
        Assert.Equal(nudge.PredictedChange, nudge.ActualChange, Math.Abs(nudge.PredictedChange) * 0.05);
    }

    [Fact]
    public void Nudge_that_rounds_to_nothing_leaves_the_value_and_the_loss_unchanged()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ");
        var value = weights.Get(ParamNames.W1).Data[0];
        var step = MathF.Abs(value) * 1e-9f + 1e-12f;

        var nudge = Backward.Nudge(weights, window, ParamNames.W1, 0, step, 1f);

        Assert.Equal(0f, nudge.ActualDelta);
        Assert.Equal(nudge.OldValue, nudge.NewValue);
        Assert.Equal(0.0, nudge.ActualChange);
    }

    [Fact]
    public void Cancelled_token_stops_inspection_loss_and_nudge()
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var window = Encode("the cat ");
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        Assert.Throws<OperationCanceledException>(() => Backward.Inspect(weights, window, cts.Token));
        Assert.Throws<OperationCanceledException>(() => Backward.Loss(weights, [window], cts.Token));
        Assert.Throws<OperationCanceledException>(() => Backward.LossAndGradients(weights, [window], cts.Token));
        Assert.Throws<OperationCanceledException>(() => Backward.Nudge(weights, window, ParamNames.W1, 0, 0.001f, 0f, cts.Token));
    }

    [Fact]
    public void Inspect_rejects_windows_shorter_than_two_tokens()
    {
        Assert.Throws<ArgumentException>(() => Backward.Inspect(TrainingFixtures.NoisyWeights(7), [1]));
    }

    private static bool IsMasked(Tensor t, int index) => index % t.Cols > index / t.Cols;

    private static int StableSeed(string name) => name.Aggregate(17, (hash, c) => unchecked((hash * 31) + c));

    private static IEnumerable<int> Sample(int length, int seed)
    {
        if (length <= 24)
        {
            return Enumerable.Range(0, length);
        }

        var rng = new DeterministicRandom(seed);
        var indices = new SortedSet<int> { 0, length - 1 };
        while (indices.Count < 24)
        {
            indices.Add((int)(rng.NextUInt64() % (ulong)length));
        }

        return indices;
    }

    private static double Perturbed(ModelWeights weights, BackwardInspection inspection, string name, int index, float delta) =>
        ReferenceLoss(weights, inspection.Input, inspection.Targets, name, index, delta);

    /// <summary>
    /// A test-only forward pass that reads every intermediate it computes; <paramref name="overrideName"/> adds
    /// <paramref name="delta"/> to one entry of the named value, and everything downstream (every branch) is recomputed from it.
    /// </summary>
    private static double ReferenceLoss(ModelWeights w, int[] input, int[] targets, string? overrideName, int index, float delta)
    {
        Tensor Node(string name, Tensor value)
        {
            if (name != overrideName)
            {
                return value;
            }

            var copy = value.Clone();
            copy.Data[index] += delta;
            return copy;
        }

        var cfg = w.Config;
        var t = input.Length;
        var hs = cfg.HeadSize;
        var tok = Node("tok_embedding", TensorOps.GatherRows(w.Get(ParamNames.TokEmb), input));
        var pos = Node("pos_embedding", TensorOps.GatherRows(w.Get(ParamNames.PosEmb), Enumerable.Range(0, t).ToArray()));
        var x = Node("embedding_sum", TensorOps.Add(tok, pos));
        var ln1 = Node("block0.ln1", TensorOps.LayerNorm(x, w.Get(ParamNames.Ln1Gain), w.Get(ParamNames.Ln1Bias)));
        var q = Node("block0.attn.q", TensorOps.MatMul(ln1, w.Get(ParamNames.Wq)));
        var k = Node("block0.attn.k", TensorOps.MatMul(ln1, w.Get(ParamNames.Wk)));
        var v = Node("block0.attn.v", TensorOps.MatMul(ln1, w.Get(ParamNames.Wv)));
        var heads = new List<Tensor>();
        for (var h = 0; h < cfg.Heads; h++)
        {
            var p = $"block0.attn.head{h}.";
            var qh = Node(p + "q", TensorOps.SliceColumns(q, h * hs, hs));
            var kh = Node(p + "k", TensorOps.SliceColumns(k, h * hs, hs));
            var vh = Node(p + "v", TensorOps.SliceColumns(v, h * hs, hs));
            var scores = Node(p + "scores", TensorOps.Scale(TensorOps.MatMul(qh, TensorOps.Transpose(kh)), 1f / MathF.Sqrt(hs)));
            var masked = Node(p + "masked_scores", TensorOps.CausalMask(scores));
            var weights = Node(p + "weights", TensorOps.Softmax(masked));
            heads.Add(Node(p + "output", TensorOps.MatMul(weights, vh)));
        }

        var concat = Node("block0.attn.concat", TensorOps.ConcatColumns(heads));
        var attnOut = Node("block0.attn.out", TensorOps.MatMul(concat, w.Get(ParamNames.Wo)));
        var resid1 = Node("block0.resid1", TensorOps.Add(x, attnOut));
        var ln2 = Node("block0.ln2", TensorOps.LayerNorm(resid1, w.Get(ParamNames.Ln2Gain), w.Get(ParamNames.Ln2Bias)));
        var pre = Node("block0.ffn.pre", TensorOps.AddBias(TensorOps.MatMul(ln2, w.Get(ParamNames.W1)), w.Get(ParamNames.B1)));
        var act = Node("block0.ffn.act", TensorOps.Gelu(pre));
        var ffnOut = Node("block0.ffn.out", TensorOps.AddBias(TensorOps.MatMul(act, w.Get(ParamNames.W2)), w.Get(ParamNames.B2)));
        var resid2 = Node("block0.resid2", TensorOps.Add(resid1, ffnOut));
        var lnF = Node("ln_f", TensorOps.LayerNorm(resid2, w.Get(ParamNames.LnFGain), w.Get(ParamNames.LnFBias)));
        var logits = Node("logits", TensorOps.MatMul(lnF, TensorOps.Transpose(w.Get(ParamNames.TokEmb))));
        var probabilities = Node("probabilities", TensorOps.Softmax(logits));
        return Backward.SumCrossEntropy(probabilities, targets) / targets.Length;
    }
}

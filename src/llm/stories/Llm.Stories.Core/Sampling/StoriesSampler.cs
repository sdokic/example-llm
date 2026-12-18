using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Core.Sampling;

/// <summary>Sampling settings. <see cref="TopK"/> 0 means no limit. <see cref="Candidates"/> is how many of
/// the most likely tokens each step reports (0 reports none); it never changes which token is drawn.</summary>
public sealed record GenerationOptions(float Temperature = 0.8f, int TopK = 40, long Seed = 42, int MaxTokens = 200, int Candidates = 0)
{
   public IReadOnlyList<string> Problems()
   {
      var problems = new List<string>();
      if (!(Temperature > 0) || !float.IsFinite(Temperature))
         problems.Add($"temperature must be above 0 (was {Temperature}).");
      if (TopK < 0)
         problems.Add($"top-k must be 0 (no limit) or more (was {TopK}).");
      if (MaxTokens < 1)
         problems.Add($"max tokens must be at least 1 (was {MaxTokens}).");
      if (Candidates < 0)
         problems.Add($"candidates must be 0 or more (was {Candidates}).");
      return problems;
   }
}

public enum FinishReason
{
   /// <summary>The model produced the end-of-story token.</summary>
   EndOfStory,

   /// <summary>The token limit was reached first.</summary>
   Length,
}

/// <summary>One of the most likely tokens at a step. <see cref="Probability"/> is over the whole vocabulary
/// after temperature; <see cref="KeptByTopK"/> is false for tokens that top-k excluded.</summary>
public sealed record TokenCandidate(int TokenId, double Probability, bool KeptByTopK);

/// <summary>One sampled token and the text that became complete with it (possibly empty while a UTF-8
/// character is still split across tokens). <see cref="Probability"/> is the probability the draw used
/// (after top-k, renormalized); <see cref="VocabProbability"/> is the token's probability over the whole
/// vocabulary after temperature, the same scale as <see cref="Candidates"/>.</summary>
public sealed record GeneratedToken(
   int Id,
   string Text,
   double Probability,
   double VocabProbability = 0,
   int ContextStart = 0,
   IReadOnlyList<TokenCandidate>? Candidates = null);

public sealed record GenerationResult(string Prompt, string Text, IReadOnlyList<int> Ids, FinishReason Finish);

/// <summary>Generation from the stories model. Each step feeds the last <c>context</c> tokens (positions
/// restart at 0 for that window, as in the tiny model), runs a forward pass that only computes the last
/// position, applies temperature and top-k, and samples with a seeded generator: the same weights,
/// prompt and settings always give the same text. Stops at the end-of-story token or the limit.</summary>
public sealed class StoriesSampler
{
   private readonly StoriesTransformer _model;
   private readonly IStoryTokenizer _tokenizer;

   public StoriesSampler(StoriesTransformer model, IStoryTokenizer tokenizer)
   {
      ArgumentNullException.ThrowIfNull(model);
      ArgumentNullException.ThrowIfNull(tokenizer);
      _model = model;
      _tokenizer = tokenizer;
   }

   /// <summary>The token ids a prompt starts from: its tokens, or just the end-of-story token for an empty
   /// prompt (nothing to continue from, so start as a story starts).</summary>
   public IReadOnlyList<int> EncodePrompt(string prompt)
   {
      ArgumentNullException.ThrowIfNull(prompt);
      var ids = _tokenizer.Encode(prompt);
      return ids.Length == 0 ? [_tokenizer.EndId] : ids;
   }

   /// <summary>Streams the tokens one by one. The end-of-story token ends the stream and is not yielded.</summary>
   public IEnumerable<GeneratedToken> Stream(StoriesWeights weights, string prompt, GenerationOptions options, Action<FinishReason>? finished = null,
      CancellationToken cancellation = default)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(prompt);
      ArgumentNullException.ThrowIfNull(options);

      var problems = options.Problems();
      if (problems.Count > 0)
         throw new ArgumentException("Invalid generation options: " + string.Join(" ", problems), nameof(options));
      if (weights.Config.Vocab != _tokenizer.VocabSize)
         throw new ArgumentException($"The weights have a vocabulary of {weights.Config.Vocab}, the tokenizer has {_tokenizer.VocabSize}.", nameof(weights));

      var context = weights.Config.Context;
      var vocab = weights.Config.Vocab;
      var ids = new List<int>(EncodePrompt(prompt));

      var activations = new StoriesActivations(weights.Config, 1, context);
      var random = new DeterministicRandom(options.Seed);
      var decoder = _tokenizer.CreateDecoder();
      var logits = new float[vocab];
      var order = new int[vocab];
      var probabilities = new float[vocab];

      for (var produced = 0; produced < options.MaxTokens; produced++)
      {
         cancellation.ThrowIfCancellationRequested();

         var start = Math.Max(0, ids.Count - context);
         var window = ids.GetRange(start, ids.Count - start).ToArray();
         _model.Forward(weights, window, 1, window.Length, activations, lastOnly: true).CopyTo(logits);

         var id = Sample(logits, options, random, order, probabilities, out var probability, out var vocabProbability, out var candidates);
         if (id == _tokenizer.EndId)
         {
            finished?.Invoke(FinishReason.EndOfStory);
            var rest = decoder.Finish();
            if (rest.Length > 0)
               yield return new GeneratedToken(-1, rest, 1.0);
            yield break;
         }

         ids.Add(id);
         yield return new GeneratedToken(id, decoder.Append(id), probability, vocabProbability, start, candidates);
      }

      var tail = decoder.Finish();
      finished?.Invoke(FinishReason.Length);
      if (tail.Length > 0)
         yield return new GeneratedToken(-1, tail, 1.0);
   }

   /// <summary>The logits of the next token after <paramref name="ids"/>: the model sees the last
   /// <c>context</c> ids, exactly as a generation step does. Also returns where that window starts.</summary>
   public float[] NextLogits(StoriesWeights weights, IReadOnlyList<int> ids, out int contextStart)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(ids);
      if (ids.Count == 0)
         throw new ArgumentException("At least one token is needed.", nameof(ids));
      if (weights.Config.Vocab != _tokenizer.VocabSize)
         throw new ArgumentException($"The weights have a vocabulary of {weights.Config.Vocab}, the tokenizer has {_tokenizer.VocabSize}.", nameof(weights));

      var context = weights.Config.Context;
      contextStart = Math.Max(0, ids.Count - context);
      var window = ids.Skip(contextStart).ToArray();
      var activations = new StoriesActivations(weights.Config, 1, context);
      var logits = new float[weights.Config.Vocab];
      _model.Forward(weights, window, 1, window.Length, activations, lastOnly: true).CopyTo(logits);
      return logits;
   }

   /// <summary>The token a generation with this seed would draw first from these logits: the same rule and the
   /// same generator state as the first step of <see cref="Stream"/>.</summary>
   public static (int TokenId, double SampledProbability, double Probability) DrawFirst(float[] logits, float temperature, int topK, long seed)
   {
      var vocab = logits.Length;
      var options = new GenerationOptions(temperature, topK, seed, 1, Candidates: 0);
      var id = Sample(logits, options, new DeterministicRandom(seed), new int[vocab], new float[vocab], out var sampled, out var vocabProbability, out _);
      return (id, sampled, vocabProbability);
   }

   /// <summary>Generates the whole text (the prompt is not included in <see cref="GenerationResult.Text"/>).</summary>
   public GenerationResult Generate(StoriesWeights weights, string prompt, GenerationOptions options, CancellationToken cancellation = default)
   {
      var text = new System.Text.StringBuilder();
      var generated = new List<int>();
      var finish = FinishReason.Length;
      foreach (var token in Stream(weights, prompt, options, reason => finish = reason, cancellation))
      {
         text.Append(token.Text);
         if (token.Id >= 0)
            generated.Add(token.Id);
      }

      return new GenerationResult(prompt, text.ToString(), generated, finish);
   }

   /// <summary>Temperature, then top-k (ties go to the lower id, so the choice is deterministic),
   /// softmax over the kept logits, and one draw from the seeded generator. The candidate report is a
   /// separate computation and never changes the draw.</summary>
   internal static int Sample(float[] logits, GenerationOptions options, DeterministicRandom random, int[] order, float[] probabilities,
      out double probability, out double vocabProbability, out IReadOnlyList<TokenCandidate>? candidates)
   {
      var vocab = logits.Length;
      var keep = options.TopK is 0 || options.TopK >= vocab ? vocab : options.TopK;

      for (var i = 0; i < vocab; i++)
         order[i] = i;

      if (keep < vocab)
      {
         // Partial selection by value (descending), ties by id (ascending).
         Array.Sort(order, (a, b) =>
         {
            var byValue = logits[b].CompareTo(logits[a]);
            return byValue != 0 ? byValue : a.CompareTo(b);
         });
      }

      var kept = order.AsSpan(0, keep);
      var scaled = new float[keep];
      for (var i = 0; i < keep; i++)
         scaled[i] = logits[kept[i]] / options.Temperature;

      Ops.SoftmaxRow(scaled, probabilities.AsSpan(0, keep));

      var draw = random.NextDouble();
      var cumulative = 0.0;
      var chosen = kept[keep - 1];
      var chosenProbability = probabilities[keep - 1];
      for (var i = 0; i < keep; i++)
      {
         cumulative += probabilities[i];
         if (draw < cumulative)
         {
            chosen = kept[i];
            chosenProbability = probabilities[i];
            break;
         }
      }

      probability = chosenProbability;
      (vocabProbability, candidates) = Describe(logits, options, keep, chosen);
      return chosen;
   }

   /// <summary>The chosen token's probability over the whole vocabulary after temperature, and the top
   /// candidates with the same scale. Ranks follow the same order as top-k: value descending, id ascending.</summary>
   private static (double ChosenProbability, IReadOnlyList<TokenCandidate>? Candidates) Describe(float[] logits, GenerationOptions options, int keep, int chosen)
   {
      var vocab = logits.Length;
      var max = float.NegativeInfinity;
      foreach (var v in logits)
         max = MathF.Max(max, v);

      var sum = 0.0;
      var exps = new double[vocab];
      for (var i = 0; i < vocab; i++)
      {
         exps[i] = Math.Exp((logits[i] - max) / (double)options.Temperature);
         sum += exps[i];
      }

      var chosenProbability = exps[chosen] / sum;
      if (options.Candidates == 0)
         return (chosenProbability, null);

      var count = Math.Min(options.Candidates, vocab);
      var ranked = NextTokenDistribution.Rank(logits);

      var list = new TokenCandidate[count];
      for (var r = 0; r < count; r++)
         list[r] = new TokenCandidate(ranked[r], exps[ranked[r]] / sum, r < keep);
      return (chosenProbability, list);
   }
}

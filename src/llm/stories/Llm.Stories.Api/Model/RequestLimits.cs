using Llm.Stories.Api.Contracts;

namespace Llm.Stories.Api.Model;

/// <summary>The one definition of request limits and omitted-field defaults. Validators read these values and
/// <c>GET /api/stories/model</c> publishes them, so a client never keeps a second copy.</summary>
public static class RequestLimits
{
   /// <summary>Longest prompt or tokenizer input, in characters.</summary>
   public const int MaxTextChars = 2000;

   public const float MaxTemperature = 2f;
   public const float DefaultTemperature = 0.8f;
   public const int DefaultTopK = 40;

   public const int MinMaxTokens = 1;
   public const int MaxMaxTokens = 512;
   public const int DefaultMaxTokens = 200;

   public const long DefaultSeed = 42;

   /// <summary>Largest seed: the largest integer a JavaScript client can hold exactly.</summary>
   public const long MaxSeed = 9_007_199_254_740_991;

   public const int MaxCandidates = 20;
   public const int DefaultCandidates = 5;

   /// <summary>Candidates listed by <c>/api/stories/next</c>.</summary>
   public const int MaxNextCandidates = 30;
   public const int DefaultNextCandidates = 10;

   /// <summary>Longest text the copy check accepts, and the window sizes it can search for.</summary>
   public const int MaxCopyCheckChars = 4000;
   public const int MinWindowChars = 10;
   public const int MaxWindowChars = 200;
   public const int DefaultWindowChars = 40;

   public const int DefaultPageSize = 50;
   public const int MaxPageSize = 200;
   public const int MaxQueryChars = 100;

   /// <summary>Generations that may run at once; the next one gets 503 <c>busy</c> immediately.</summary>
   public const int MaxConcurrentGenerations = 2;

   public static CapabilitiesDto Capabilities(int vocabSize) => new(
      new GenerationLimitsDto(
         new NumberLimitDto(0, MaxTemperature, false, true, DefaultTemperature),
         new NumberLimitDto(0, vocabSize, true, false, DefaultTopK),
         new NumberLimitDto(MinMaxTokens, MaxMaxTokens, true, false, DefaultMaxTokens),
         new NumberLimitDto(0, MaxSeed, true, false, DefaultSeed),
         new NumberLimitDto(0, MaxCandidates, true, false, DefaultCandidates),
         MaxTextChars),
      new TokenizeLimitsDto(MaxTextChars),
      new VocabularyLimitsDto(new NumberLimitDto(1, MaxPageSize, true, false, DefaultPageSize), MaxQueryChars),
      new NextLimitsDto(
         new NumberLimitDto(1, MaxNextCandidates, true, false, DefaultNextCandidates),
         new NumberLimitDto(0, MaxTemperature, false, true, DefaultTemperature),
         new NumberLimitDto(0, vocabSize, true, false, DefaultTopK),
         new NumberLimitDto(0, MaxSeed, true, false, DefaultSeed),
         MaxTextChars),
      new CopyCheckLimitsDto(MaxCopyCheckChars, new NumberLimitDto(MinWindowChars, MaxWindowChars, true, false, DefaultWindowChars)));
}

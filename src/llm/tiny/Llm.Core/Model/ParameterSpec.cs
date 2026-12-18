namespace Llm.Core.Model;

/// <summary>The ordered list of parameter tensors for a config. Counts are computed from the shapes, never hardcoded.</summary>
public sealed class ParameterSpec
{
   private ParameterSpec(ModelConfig config, IReadOnlyList<ParameterInfo> parameters)
   {
      Config = config;
      Parameters = parameters;
   }

   public ModelConfig Config { get; }

   public IReadOnlyList<ParameterInfo> Parameters { get; }

   public int TotalCount => Parameters.Sum(p => p.Count);

   public ParameterInfo Get(string name) =>
       Parameters.FirstOrDefault(p => p.Name == name) ?? throw new KeyNotFoundException($"Unknown parameter '{name}'.");

   public static ParameterSpec For(ModelConfig config)
   {
      ArgumentNullException.ThrowIfNull(config);
      int v = config.VocabSize, d = config.DModel, c = config.ContextLength, f = config.FeedForward;
      ParameterInfo[] parameters =
      [
          new(ParamNames.TokEmb, [v, d]),
            new(ParamNames.PosEmb, [c, d]),
            new(ParamNames.Ln1Gain, [d]),
            new(ParamNames.Ln1Bias, [d]),
            new(ParamNames.Wq, [d, d]),
            new(ParamNames.Wk, [d, d]),
            new(ParamNames.Wv, [d, d]),
            new(ParamNames.Wo, [d, d]),
            new(ParamNames.Ln2Gain, [d]),
            new(ParamNames.Ln2Bias, [d]),
            new(ParamNames.W1, [d, f]),
            new(ParamNames.B1, [f]),
            new(ParamNames.W2, [f, d]),
            new(ParamNames.B2, [d]),
            new(ParamNames.LnFGain, [d]),
            new(ParamNames.LnFBias, [d]),
        ];
      return new ParameterSpec(config, parameters);
   }
}

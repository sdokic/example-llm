namespace Llm.Core.Sampling;

/// <summary>One generated token and the distribution it was drawn from.</summary>
/// <param name="Token">The chosen token id.</param>
/// <param name="Text">The chosen token as text.</param>
/// <param name="Probabilities">The distribution sampled from, after temperature and top-k.
/// Length is the vocabulary size.</param>
/// <param name="ContextStart">Index in the full token sequence where the context
/// window used for this step begins.</param>
public sealed record GenerationStep(int Token, string Text, float[] Probabilities, int ContextStart);

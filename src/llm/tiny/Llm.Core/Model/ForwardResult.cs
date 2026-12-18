using Llm.Core.Tensors;

namespace Llm.Core.Model;

/// <summary>Logits and probabilities for every input position. Shape [T x vocab].</summary>
public sealed record ForwardResult(Tensor Logits, Tensor Probabilities);

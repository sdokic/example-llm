using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;

namespace Llm.Api.Model;

/// <summary>Produces the generation steps. The default is <see cref="Sampler.Generate"/>; tests replace it to inject failures.</summary>
public delegate IEnumerable<GenerationStep> GenerationSource(
    Transformer model, ITokenizer tokenizer, string prompt, int steps, float temperature, int topK, long seed, CancellationToken cancellationToken);

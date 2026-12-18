namespace Llm.Core.Model;

public sealed partial class ModelWeights
{
    private sealed class TensorDto
    {
        [System.Text.Json.Serialization.JsonPropertyName("shape")]
        public int[]? Shape { get; set; }

        [System.Text.Json.Serialization.JsonPropertyName("data")]
        public float[]? Data { get; set; }
    }
}

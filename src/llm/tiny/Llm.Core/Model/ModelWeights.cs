using System.Text.Json;
using Llm.Core.Sampling;
using Llm.Core.Tensors;

namespace Llm.Core.Model;

/// <summary>
/// All parameters of the model, as named, shaped tensors. JSON format: an object whose keys are tensor names and
/// whose values are <c>{ "shape": [...], "data": [...] }</c> with row-major data.
/// </summary>
public sealed partial class ModelWeights
{
   private readonly Dictionary<string, Tensor> _tensors;

   public ModelWeights(ModelConfig config, IReadOnlyDictionary<string, Tensor> tensors)
   {
      ArgumentNullException.ThrowIfNull(config);
      ArgumentNullException.ThrowIfNull(tensors);
      Config = config;
      Spec = ParameterSpec.For(config);

      foreach (var name in tensors.Keys)
      {
         if (Spec.Parameters.All(p => p.Name != name))
         {
            throw new InvalidDataException($"Unknown tensor '{name}'.");
         }
      }

      _tensors = [];
      foreach (var p in Spec.Parameters)
      {
         if (!tensors.TryGetValue(p.Name, out var tensor))
         {
            throw new InvalidDataException($"Missing tensor '{p.Name}'.");
         }

         if (!tensor.Shape.AsSpan().SequenceEqual(p.Shape))
         {
            throw new InvalidDataException(
                $"Tensor '{p.Name}' has shape [{string.Join(", ", tensor.Shape)}] but the config needs [{string.Join(", ", p.Shape)}].");
         }

         _tensors[p.Name] = tensor;
      }
   }

   public ModelConfig Config { get; }

   public ParameterSpec Spec { get; }

   public Tensor Get(string name) =>
       _tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"Unknown tensor '{name}'.");

   /// <summary>
   /// A deep copy: every tensor is cloned, so changing the copy never changes the original
   /// (the trainer updates a copy in place).
   /// </summary>
   public ModelWeights Clone() =>
       new(Config, _tensors.ToDictionary(pair => pair.Key, pair => pair.Value.Clone()));

   /// <summary>
   /// A copy with one value replaced. Only the edited tensor is cloned; the others are shared, which is safe because
   /// the model never writes to weights. The original is not changed.
   /// </summary>
   /// <param name="name">Tensor name.</param>
   /// <param name="index">Flat row-major index into the tensor.</param>
   /// <param name="value">New value. Must be a finite number.</param>
   public ModelWeights WithValue(string name, int index, float value)
   {
      var original = Get(name);
      if (index < 0 || index >= original.Length)
      {
         throw new ArgumentOutOfRangeException(nameof(index), index,
             $"Index {index} is outside tensor '{name}', which has {original.Length} values (0 to {original.Length - 1}).");
      }

      if (!float.IsFinite(value))
      {
         throw new ArgumentException($"The new value for '{name}' must be a finite number.", nameof(value));
      }

      var edited = original.Clone();
      edited.Data[index] = value;
      var tensors = new Dictionary<string, Tensor>(_tensors) { [name] = edited };
      return new ModelWeights(Config, tensors);
   }

   /// <summary>
   /// Seeded random weights for tests and demos. They are not trained and produce meaningless text.
   /// </summary>
   public static ModelWeights CreateRandom(ModelConfig config, long seed, float stdDev = 0.2f)
   {
      var rng = new DeterministicRandom(seed);
      var tensors = new Dictionary<string, Tensor>();

      foreach (var p in ParameterSpec.For(config).Parameters)
      {
         var tensor = new Tensor(p.Shape);
         if (p.Name.EndsWith(".gain", StringComparison.Ordinal))
         {
            Array.Fill(tensor.Data, 1f);
         }
         else if (!p.Name.Contains(".bias", StringComparison.Ordinal) && p.Name is not (ParamNames.B1 or ParamNames.B2))
         {
            for (var i = 0; i < tensor.Length; i++)
            {
               tensor.Data[i] = (float)(rng.NextGaussian() * stdDev);
            }
         }

         tensors[p.Name] = tensor;
      }

      return new ModelWeights(config, tensors);
   }

   public static ModelWeights FromJson(ModelConfig config, string json)
   {
      var dto = JsonSerializer.Deserialize<Dictionary<string, TensorDto>>(json)
                ?? throw new InvalidDataException("Weights JSON is empty.");

      var tensors = new Dictionary<string, Tensor>();
      foreach (var (name, t) in dto)
      {
         if (t.Shape is null || t.Data is null)
            throw new InvalidDataException($"Tensor '{name}' needs both 'shape' and 'data'.");

         try
         {
            tensors[name] = new Tensor(t.Shape, t.Data);
         }
         catch (ArgumentException e)
         {
            throw new InvalidDataException($"Tensor '{name}' is invalid: {e.Message}", e);
         }
      }

      return new ModelWeights(config, tensors);
   }

   public string ToJson()
   {
      var dto = Spec.Parameters.ToDictionary(p => p.Name, p => new TensorDto { Shape = p.Shape, Data = _tensors[p.Name].Data });
      return JsonSerializer.Serialize(dto);
   }
}

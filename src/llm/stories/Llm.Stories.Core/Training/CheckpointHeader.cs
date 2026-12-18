using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Core.Training;

/// <summary>What a checkpoint records besides the numbers.</summary>
public sealed record CheckpointHeader(
   int Step,
   long Seed,
   TrainOptions Options,
   StoriesConfig Config,
   string TokenizerIdentity,
   double InitialValidationLoss,
   double LastTrainLoss,
   double LastValidationLoss,
   double ElapsedSeconds);

/// <summary>The fixed part and the JSON header of a checkpoint file: magic <c>SCKP</c>, format version
/// (<c>int32</c>), header length (<c>int32</c>), the header. Reading only this part does not load the weights and
/// moments that follow, so a program that just shows the run (the API) stays small.</summary>
public static class CheckpointFormat
{
   public const string Magic = "SCKP";
   public const int FormatVersion = 1;
   public const int FixedBytes = 12;
   private const int MaxHeaderBytes = 1 << 20;

   public static readonly JsonSerializerOptions JsonOptions = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

   public static byte[] SerializeHeader(CheckpointHeader header) => JsonSerializer.SerializeToUtf8Bytes(header, JsonOptions);

   /// <summary>Reads and validates the header of the file at <paramref name="path"/>.</summary>
   /// <exception cref="InvalidDataException">Wrong magic, version, header length or header content.</exception>
   public static CheckpointHeader ReadHeader(string path)
   {
      using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096);
      return ReadHeader(stream, path, out _);
   }

   /// <summary>Reads the header from an open stream positioned at the start; leaves it after the header.</summary>
   public static CheckpointHeader ReadHeader(FileStream stream, string path, out int headerLength)
   {
      Span<byte> fixedPart = stackalloc byte[FixedBytes];
      if (stream.Read(fixedPart) < FixedBytes)
         throw new InvalidDataException($"{path} is too short to be a checkpoint.");
      if (!fixedPart[..4].SequenceEqual(Encoding.ASCII.GetBytes(Magic)))
         throw new InvalidDataException($"{path} is not a checkpoint (wrong magic bytes, expected {Magic}).");

      var version = BinaryPrimitives.ReadInt32LittleEndian(fixedPart[4..]);
      if (version != FormatVersion)
         throw new InvalidDataException($"{path} has checkpoint format version {version}, this program reads version {FormatVersion}.");

      var length = BinaryPrimitives.ReadInt32LittleEndian(fixedPart[8..]);
      if (length < 2 || length > MaxHeaderBytes || length > stream.Length - FixedBytes)
         throw new InvalidDataException($"{path} has an invalid header length ({length}).");

      var bytes = new byte[length];
      stream.ReadExactly(bytes);

      CheckpointHeader header;
      try
      {
         header = JsonSerializer.Deserialize<CheckpointHeader>(bytes, JsonOptions)
            ?? throw new InvalidDataException($"{path}: the header is empty.");
      }
      catch (JsonException e)
      {
         throw new InvalidDataException($"{path}: the header is not valid JSON ({e.Message}).", e);
      }

      if (header.Config is null || header.Options is null || header.TokenizerIdentity is null)
         throw new InvalidDataException($"{path}: the header lacks the config, the options or the tokenizer identity.");
      var problems = header.Config.Problems();
      if (problems.Count > 0)
         throw new InvalidDataException($"{path}: the config in the header is invalid. {string.Join(" ", problems)}");

      headerLength = length;
      return header;
   }
}

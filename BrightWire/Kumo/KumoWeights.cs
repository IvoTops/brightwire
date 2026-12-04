using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace BrightWire.Kumo;

/// <summary>Reads the float storages of the two published PyTorch archives directly.
/// The SHA-256 identifies their exact tensor order, dimensions, strides and byte order.
/// No pickle instructions are interpreted.</summary>
internal sealed class KumoWeights
{
    const string ClassifierHash = "1FF91F484E19021AAF7D9EFF6CC07E6D95A60B4AAAD473E83E2AB2C3BFD2B617";
    const string RegressorHash = "FC672F536501D64356036050AC2ACEA7E46927F7B9AD38366ABE048F88E7D423";
    internal readonly List<float[]> Storages = [];
    readonly Func<int, int, float[]>? _read;
    readonly Random? _random;

    internal KumoWeights(Random random) => _random = random;
    internal KumoWeights(Func<int, int, float[]> read) => _read = read;
    internal KumoWeights(ZipArchive archive, bool classifier)
    {
        var prefix = classifier ? "classifier/data/" : "regressor/data/";
        _read = (index, count) => {
            var entry = archive.GetEntry(prefix + index);
            if (entry == null || entry.Length != (long)count * sizeof(float))
                throw new InvalidDataException($"Invalid checkpoint storage {entry?.FullName} (expected {count} floats)");
            using var stream = entry.Open();
            return ReadFloats(stream, count);
        };
    }

    internal static float[] ReadFloats(Stream stream, int count)
    {
        var data = new float[count];
        stream.ReadExactly(MemoryMarshal.AsBytes(data.AsSpan()));
        return data;
    }

    internal static bool Identify(Stream stream)
    {
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("Kumo checkpoint storage requires a little-endian platform");
        var hash = Convert.ToHexString(SHA256.HashData(stream));
        stream.Position = 0;
        return hash switch {
            ClassifierHash => true,
            RegressorHash => false,
            _ => throw new InvalidDataException("Expected NVIDIA Kumo-Tabular v1.0.1 small/classifier.pt or small/regressor.pt")
        };
    }

    // Initialization only runs when creating a model from scratch. Positive bounds use
    // uniform draws; gain and rotary buffers have their own fixed initialization.
    internal float[] Read(int count, float bound = 0, bool ones = false, bool rotary = false)
    {
        var data = _read?.Invoke(Storages.Count, count) ?? new float[count];
        if (data.Length != count)
            throw new InvalidDataException("Incorrect Kumo tensor length");
        if (_random != null) {
            if (ones) Array.Fill(data, 1f);
            else if (rotary)
                for (int i = 0; i < count; i++) data[i] = MathF.Pow(100_000, -i / (float)count);
            else if (bound > 0)
                for (int i = 0; i < count; i++) data[i] = bound * (2 * _random.NextSingle() - 1);
        }
        Storages.Add(data);
        return data;
    }

    internal KumoLinear Linear(int inputs, int outputs) =>
        new(Read(checked(inputs * outputs), MathF.Sqrt(6f / (inputs + outputs))), Read(outputs));
}

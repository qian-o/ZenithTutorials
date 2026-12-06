using System.Numerics;
using System.Runtime.InteropServices;

namespace ZenithTutorials.Helpers;

internal static class GeometryHelper
{
    private static readonly (Vector3 Normal, Vector3 Up)[] CubeFaces =
    [
        (new(0.0f, 0.0f, 1.0f), new(0.0f, 1.0f, 0.0f)),
        (new(0.0f, 0.0f, -1.0f), new(0.0f, 1.0f, 0.0f)),
        (new(-1.0f, 0.0f, 0.0f), new(0.0f, 1.0f, 0.0f)),
        (new(1.0f, 0.0f, 0.0f), new(0.0f, 1.0f, 0.0f)),
        (new(0.0f, 1.0f, 0.0f), new(0.0f, 0.0f, -1.0f)),
        (new(0.0f, -1.0f, 0.0f), new(0.0f, 0.0f, 1.0f))
    ];

    public static (BoxVertex[] Vertices, uint[] Indices) CreateRoundedBox(int bevelSegments, Vector3 halfExtents, float bevelRadius)
    {
        int divisions = (2 * bevelSegments) + 1;
        int stride = divisions + 1;
        Vector3 inner = halfExtents - new Vector3(bevelRadius);
        BoxVertex[] vertices = new BoxVertex[CubeFaces.Length * stride * stride];
        uint[] indices = new uint[CubeFaces.Length * divisions * divisions * 6];
        int vertexOffset = 0;
        int indexOffset = 0;

        for (int face = 0; face < CubeFaces.Length; face++)
        {
            (Vector3 normal, Vector3 up) = CubeFaces[face];
            Vector3 right = Vector3.Cross(up, normal);
            uint faceBase = (uint)vertexOffset;

            for (int y = 0; y < stride; y++)
            {
                SampleBevelAxis(y, bevelSegments, out float signY, out float tanY);

                for (int x = 0; x < stride; x++)
                {
                    SampleBevelAxis(x, bevelSegments, out float signX, out float tanX);

                    Vector3 smoothNormal = Vector3.Normalize(normal + (right * tanX) + (up * tanY));
                    Vector3 octantSign = normal + (right * signX) + (up * signY);
                    Vector3 position = (octantSign * inner) + (smoothNormal * bevelRadius);

                    vertices[vertexOffset++] = new(position, smoothNormal);
                }
            }

            for (int y = 0; y < divisions; y++)
            {
                for (int x = 0; x < divisions; x++)
                {
                    uint v00 = faceBase + (uint)((y * stride) + x);
                    uint v10 = v00 + 1;
                    uint v01 = v00 + (uint)stride;
                    uint v11 = v01 + 1;

                    indices[indexOffset++] = v00;
                    indices[indexOffset++] = v10;
                    indices[indexOffset++] = v11;
                    indices[indexOffset++] = v00;
                    indices[indexOffset++] = v11;
                    indices[indexOffset++] = v01;
                }
            }
        }

        return (vertices, indices);
    }

    public static (SphereVertex[] Vertices, SphereTriangle[] Triangles) CreateSphereMeshlets(int faceSegments, float radius)
    {
        int faceStride = faceSegments + 1;
        SphereVertex[] vertices = new SphereVertex[CubeFaces.Length * faceStride * faceStride];
        int vertexOffset = 0;

        for (int face = 0; face < CubeFaces.Length; face++)
        {
            (Vector3 normal, Vector3 up) = CubeFaces[face];
            Vector3 right = Vector3.Cross(up, normal);

            for (int y = 0; y < faceStride; y++)
            {
                float tanY = MathF.Tan(MathF.PI * 0.25f * (((float)y / faceSegments * 2.0f) - 1.0f));

                for (int x = 0; x < faceStride; x++)
                {
                    float tanX = MathF.Tan(MathF.PI * 0.25f * (((float)x / faceSegments * 2.0f) - 1.0f));
                    Vector3 sphereNormal = Vector3.Normalize(normal + (right * tanX) + (up * tanY));

                    vertices[vertexOffset++] = new(sphereNormal * radius, sphereNormal);
                }
            }
        }

        SphereTriangle[] triangles = new SphereTriangle[faceSegments * faceSegments * 2];
        int triangleOffset = 0;

        for (int y = 0; y < faceSegments; y++)
        {
            for (int x = 0; x < faceSegments; x++)
            {
                uint v00 = (uint)((y * faceStride) + x);
                uint v10 = v00 + 1;
                uint v01 = v00 + (uint)faceStride;
                uint v11 = v01 + 1;

                triangles[triangleOffset++] = new(v00, v10, v11);
                triangles[triangleOffset++] = new(v00, v11, v01);
            }
        }

        return (vertices, triangles);
    }

    private static void SampleBevelAxis(int index, int bevelSegments, out float sign, out float tanAngle)
    {
        if (index <= bevelSegments)
        {
            sign = -1.0f;
            tanAngle = -MathF.Tan(MathF.PI * 0.25f * (1.0f - ((float)index / bevelSegments)));
        }
        else
        {
            sign = 1.0f;
            tanAngle = MathF.Tan(MathF.PI * 0.25f * ((float)(index - bevelSegments - 1) / bevelSegments));
        }
    }

    [StructLayout(LayoutKind.Explicit, Size = 24)]
    public readonly struct BoxVertex(Vector3 position, Vector3 normal)
    {
        [FieldOffset(0)]
        public readonly Vector3 Position = position;

        [FieldOffset(12)]
        public readonly Vector3 Normal = normal;
    }

    [StructLayout(LayoutKind.Explicit, Size = 32)]
    public readonly struct SphereVertex(Vector3 position, Vector3 normal)
    {
        [FieldOffset(0)]
        public readonly Vector3 Position = position;

        [FieldOffset(16)]
        public readonly Vector3 Normal = normal;
    }

    [StructLayout(LayoutKind.Explicit, Size = 16)]
    public readonly struct SphereTriangle(uint index0, uint index1, uint index2)
    {
        [FieldOffset(0)]
        public readonly uint Index0 = index0;

        [FieldOffset(4)]
        public readonly uint Index1 = index1;

        [FieldOffset(8)]
        public readonly uint Index2 = index2;
    }
}

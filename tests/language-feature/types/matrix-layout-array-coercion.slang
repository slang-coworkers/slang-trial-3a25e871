// An explicit `row_major` / `column_major` on an array of matrices must not stop it being
// converted to a plain array of the same matrix type (or back). Matrix layout is a storage
// attribute, so these conversions preserve values: every sum below stays the sum of 1..12,
// which an accidental transpose or re-layout would change.

//TEST:INTERPRET(filecheck=CHECK):

//TEST:SIMPLE: -target hlsl -profile cs_6_0 -entry main -no-codegen
//TEST:SIMPLE: -target glsl -profile cs_6_0 -entry main -no-codegen
//TEST:SIMPLE: -target metal -entry main -stage compute -no-codegen
//TEST:SIMPLE(filecheck=SPV): -target spirv-asm -profile cs_6_0 -entry main

// SPV: OpEntryPoint

cbuffer Skin
{
    row_major float4x4 bones[4];
    column_major float4x4 inverseBones[4];
}

struct S
{
    row_major float3x2 m[2];
    int pad;
}

StructuredBuffer<S> sb;

float sumPlain(float3x2 x[2])
{
    float r = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 2; ++k)
                r += x[i][j][k];
    return r;
}

float sumRowMajor(row_major float3x2 x[2])
{
    float r = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 2; ++k)
                r += x[i][j][k];
    return r;
}

float sumNested(row_major float3x2 x[2][2])
{
    float r = 0;
    for (int i = 0; i < 2; ++i)
        r += sumRowMajor(x[i]);
    return r;
}

// an unsized plain-array parameter also receives a sized row_major array
float sumUnsized(float4x4 x[])
{
    float r = 0;
    for (int i = 0; i < 4; ++i)
        r += x[i][3][3];
    return r;
}

// The cbuffer and StructuredBuffer array forms convert to plain arrays too. These are not
// called from `main`, but the conversions are checked with the rest of the module, so a
// regression fails this test with the same E30019.
float useBones(float4x4 b[4], uint i)
{
    // cbuffer array -> plain parameter, plain local, and unsized plain parameter
    float4x4 local[4] = bones;
    return b[i][3][3] + local[i][3][3] + sumUnsized(bones) + inverseBones[3][3][3] +
           sb[0].m[0][2][1];
}

// A generic element count reaches IR before it is a literal, so the layout conversion
// inside survives lowering unspecialized and only becomes an element-wise conversion
// after specialization; it must make it through both stages.
float sumGeneric<int N>(row_major float3x2 x[N])
{
    float3x2 y[N] = x;
    float r = 0;
    for (int i = 0; i < N; ++i)
        r += y[i][2][1];
    return r;
}

void main()
{
    // Plain values 1..12 fill the matrices row-major (the Slang logical convention).
    float3x2 plain[2];
    plain[0] = float3x2(1, 2, 3, 4, 5, 6);
    plain[1] = float3x2(7, 8, 9, 10, 11, 12);

    // plain -> row_major parameter
    printf("A %d\n", (int)sumRowMajor(plain));
    // CHECK: A 78

    // row_major local -> plain parameter
    row_major float3x2 rm[2] = plain;
    printf("B %d\n", (int)sumPlain(rm));
    // CHECK: B 78

    // column_major local -> plain parameter
    column_major float3x2 cm[2] = plain;
    printf("C %d\n", (int)sumPlain(cm));
    // CHECK: C 78

    // nested arrays convert element-wise at every level
    row_major float3x2 nested[2][2] = { plain, plain };
    printf("D %d\n", (int)sumNested(nested));
    // CHECK: D 156

    // struct field -> plain local array
    S s;
    s.m = plain;
    float3x2 fromStruct[2] = s.m;
    printf("E %d\n", (int)sumPlain(fromStruct));
    // CHECK: E 78

    // a converted array keeps its element values: rm[0] holds 1..6 by row
    // (float3x2 is 3 rows x 2 columns), so row 2, column 1 is 6
    printf("F %d\n", (int)rm[0][2][1]);
    // CHECK: F 6

    // the same conversion under a generic element count specializes correctly
    printf("H %d\n", (int)sumGeneric<2>(plain));
    // CHECK: H 18
}

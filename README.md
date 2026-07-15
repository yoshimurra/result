# Embedding・RGB・Lab 補間の比較

`research2026` で行った、2枚の色参照画像を混ぜる3方式の比較結果です。同じプロンプト、テクスチャ、seed、推論条件を固定し、混合率 `t` を `0.0` から `1.0` まで `0.1` 刻みで変えています。

![3方式の比較](images/interpolation-comparison.jpg)

## 実験条件

| 項目 | 設定 |
|---|---|
| プロンプト | `a girl` |
| 色参照 | 2ペア（A1→B4、A3→B2） |
| テクスチャ参照 | `texture/10.png` |
| 補間方式 | Embedding、RGB、Lab |
| 混合率 | `0.0, 0.1, ..., 1.0` |
| 推論 | SDXL、50 steps、seed 42、1024×1024 |
| 生成枚数 | 2ペア × 3方式 × 11段階 = 66枚 |

`t=0` は参照A、`t=1` は参照Bに対応します。比較画像の列が混合率、行が参照ペアと補間方式です。

## 参照画像

| Pair 1 | A1 | B4 |
|---|---|---|
| 画像 | ![A1](images/color-a1.png) | ![B4](images/color-b4.png) |

| Pair 2 | A3 | B2 |
|---|---|---|
| 画像 | ![A3](images/color-a3.png) | ![B2](images/color-b2.png) |

テクスチャ参照：

![texture 10](images/texture-10.png)

## 3方式では何を混ぜているか

3方式の最大の違いは、補間を行う場所です。

```text
Embedding:  参照A ─→ CLIP特徴 ─┐
                               ├─→ 特徴を補間 ─→ IP-Adapter ─→ SDXL
            参照B ─→ CLIP特徴 ─┘

RGB / Lab:  参照A ─┐
                    ├─→ 画素を補間 ─→ 1枚の中間画像 ─→ CLIP特徴 ─→ IP-Adapter ─→ SDXL
            参照B ─┘
```

### Embedding 補間

参照AとBを別々にCLIP画像エンコーダへ入力し、得られた特徴量を線形補間します。

```text
E(t) = (1 - t) E_A + t E_B
G(t) = (1 - t) G_A + t G_B
```

`E` はカラー画像の特徴、`G` はグレースケール画像の特徴です。SADisの色・テクスチャ分離に合わせ、最終的にIP-Adapterへ渡す特徴は次の形で構成されます。

```text
image_features = color_scale × E(t)
               - subtract_scale × G(t)
               + texture_scale × texture_features
```

つまり、画像そのものではなく、モデルが認識した意味的・知覚的な表現の間を移動します。この実験では、同じ人物の構図を比較的保ちながら色調が連続的に変化する傾向が見られます。

![Embedding補間の推移](images/embedding-color-mix.jpg)

### RGB 補間

2枚の参照画像を同じサイズに揃え、各画素のR・G・B値を直接線形補間します。

```text
I_RGB(t) = (1 - t) I_A + t I_B
```

作成した中間画像をCLIPへ1回入力し、その特徴を色条件として使います。計算は単純ですが、RGB値の数値的な中間が、人間の目にとって明るさや色差の均等な中間になるとは限りません。また、位置の異なる物体や模様も画素単位で重なるため、中間参照画像の構造が複雑になり、その影響が生成結果にも現れます。

### Lab 補間

RGB画像をCIELAB色空間へ変換してから、`L*`（明度）、`a*`（緑〜赤）、`b*`（青〜黄）の各成分を線形補間し、RGBへ戻します。

```text
I_Lab(t) = Lab_to_RGB((1 - t) Lab(I_A) + t Lab(I_B))
```

Labは知覚的な色差を扱いやすい色空間なので、RGB補間よりも明度と色味を分けて中間色を作れます。ただし、本実験は最終的にその中間画像をCLIPで符号化して生成するため、「Lab上で滑らか」なことが生成画像の連続性をそのまま保証するわけではありません。

## 比較から読み取れること

- Embedding補間は、Pair 1で人物の配置や顔の向きを比較的保ったまま、黄・橙系から青・赤系へ段階的に変化しています。
- RGB/Lab補間は中間参照画像を毎回作り直すため、色だけでなく髪型、顔、装飾などの意味的特徴も変動しています。
- Pair 2では参照A/Bの色差と構造差が大きく、どの方式でも中間域の揺らぎがPair 1より目立ちます。
- RGBとLabの差は「画素をどの色空間で混ぜるか」の差です。一方、Embeddingは「特徴抽出の前か後か」が異なるため、より本質的に別の補間です。
- これは2ペア・単一seedの定性的比較です。優劣を一般化するには、複数プロンプト・seedによる評価や、色差・知覚類似度・構造保持率などの定量評価が必要です。

## WCTガイダンスの追加比較

以下は混合率 `t=0.5` に固定し、WCT（Whitening and Coloring Transform）ガイダンスの強さを変えた比較です。WCTは拡散途中の潜在特徴の統計量を参照画像側へ近づけ、色分布の反映を補助します。これはEmbedding/RGB/Labの補間位置とは別の制御です。

![WCT guidance比較](images/wct-guidance-comparison.jpg)

## 実装上の対応

`research2026` では、Embedding方式は `ip_adapter/ip_adapter.py` 内で2つのCLIP特徴を補間します。RGB/Lab方式は `infer_style_plus_color_texture.py` 内で参照画像を補間し、その1枚を既存の特徴抽出処理へ渡します。比較時は、RGB/Lab方式で二重に混合しないよう、IP-Adapter側の `color_mix` を `0.0` にしています。

## 出典

- 実験・実装: `research2026`（2026-07-15時点）
- ベース実装: [SADis](https://github.com/deepffff/SADis)
- 論文: [Free-Lunch Color-Texture Disentanglement for Stylized Image Generation](https://arxiv.org/abs/2503.14275)


# 常见设备的取值写法

这里只给"怎么把设备的输出变成工具认的字段"，具体命令以你的设备手册为准。
改命令、改正则都在命令行完成，不需要改脚本。

## 1. AT 命令（蜂窝/卫星 modem 通用风格）

设备输出：

```
AT+CSQ
+CSQ: 62,99
OK
```

CSQ 的 62 是索引，不同厂商换算不同。若按 `-113 + 2*index` 换算：

```bash
--cmd "AT+CSQ" --cn0-regex 'CSQ:\s*(\d+)' --cn0-scale 2 --cn0-offset -113
```

得到 11 dBHz 量级不对时，说明该厂商用别的换算，查手册改 scale/offset。
**换算错不会报错，只会给出错的 C/N0**，所以接好后先用已知信号核对一次。

## 2. 一次查询拿到多个量

设备输出：

```
+STATUS: cn0=48.3 rate=600 beam=B07 el=22.4 sat=S12
```

不用写正则，工具会自动把 `key=value` 抽成字段（键名需是工具认的别名）：

```bash
--cmd "AT+STATUS" --hz 5
```

## 3. 速率单位不是 bps

设备报 kbps：

```bash
--rate-regex 'rate=(\d+)' --rate-scale 1000
```

## 4. 设备只给 JSON

```bash
--source http --url http://10.0.0.2/status \
  --field cn0=payload.cn0 --field rate=payload.bitrate \
  --field beam=payload.beam --field el=payload.elevation
```

字段名本来就叫 `cn0` / `rate_bps` / `beam_id` 时，`--field` 可以全部省略。

## 5. 断链时设备不返回任何值

两种处理都可以：

- 设备报 `rate=0`：最理想，工具直接判为不可服务；
- 设备干脆不吐行：让采集程序在超时时输出一行 `{"cn0": -1, "rate": 0}`，
  否则这段时间会变成"没有样本"，中断会被低估。

## 6. 波束号怎么来

不同设备叫法不同，只要能唯一标识当前服务波束即可：`beam_id`、`cell_id`、
`spot_beam`、`BID` 都行，工具按别名匹配。**注意别把卫星号填进 beam 字段**
——那会把星间切换算成星内切换，切换次数会明显偏少。

## 7. 采样率怎么定

| 目的 | 建议 |
|---|---|
| 只看过境时长、档位台阶 | 1–2 Hz 够 |
| 中断次数与百毫秒级时长 | ≥10 Hz，最好 20 Hz |
| 毫秒级中断分布 | 别靠轮询，用 `--events` 事件日志 |

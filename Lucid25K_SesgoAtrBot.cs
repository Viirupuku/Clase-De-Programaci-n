#region Using declarations
using System;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Strategies;
using NinjaTrader.NinjaScript.Indicators;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    public class Lucid25K_SesgoAtrBot : Strategy
    {
        [NinjaProperty] public double RiskUsd { get; set; } = 75.0;
        [NinjaProperty] public double DailyLossLimitUsd { get; set; } = -112.5; // -1.5R
        [NinjaProperty] public double DailyWinCapUsd { get; set; } = 300.0;   // +4.0R (bajo 40% de $1,250)
        [NinjaProperty] public int MaxMicroContracts { get; set; } = 20;
        [NinjaProperty] public double TargetRR { get; set; } = 2.0;

        private EMA ema100;
        private ATR atr14;
        private double realizedPnlHoy;
        private DateTime fechaActiva;
        private bool bloqueadoHoy;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "Lucid25K_SesgoAtrBot";
                Calculate = Calculate.OnBarClose;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 300;
            }
            else if (State == State.DataLoaded)
            {
                ema100 = EMA(100);
                atr14  = ATR(14);
                AddChartIndicator(ema100);
            }
        }

        protected override void OnBarUpdate()
        {
            if (CurrentBar < 105) return;

            DateTime nyTime = TimeZoneInfo.ConvertTime(Time[0], TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time"));
            if (nyTime.Date != fechaActiva)
            {
                fechaActiva = nyTime.Date;
                realizedPnlHoy = 0.0;
                bloqueadoHoy = false;
            }

            if (bloqueadoHoy || realizedPnlHoy <= DailyLossLimitUsd || realizedPnlHoy >= DailyWinCapUsd)
            {
                bloqueadoHoy = true;
                return;
            }

            // Ventana operativa NY: 07:00 a 12:00
            int hm = nyTime.Hour * 100 + nyTime.Minute;
            if (hm < 700 || hm > 1200) return;

            // Evitar solape si ya hay posición abierta
            if (Position.MarketPosition != MarketPosition.Flat) return;

            // Cálculo de contratos Micro según SL en ticks (redondeo hacia abajo)
            double tickValue = Instrument.MasterInstrument.TickSize * Instrument.MasterInstrument.PointValue;
            double slDollarsPerContract = Math.Max(tickValue, (1.5 * atr14[0] / Instrument.MasterInstrument.TickSize) * tickValue);
            int qty = (int)Math.Floor(RiskUsd / slDollarsPerContract);
            qty = Math.Max(1, Math.Min(qty, MaxMicroContracts));

            // Conectar aquí las condiciones de SESGO_159_NY y ATR_CVD_EMA100 + SL/TP
        }
    }
}

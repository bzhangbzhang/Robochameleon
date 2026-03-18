%> @file ETCCMetric_v1.m
%> @brief ETCC (Extended Transmitter Constellation Closure) metric calculator
%>
%> @class ETCCMetric_v1
%> @brief ETCC metric calculator for IEEE 802.3dj DP-16QAM reference receiver
%>
%> @ingroup coreDSP
%>
%> Computes the Extended Transmitter Constellation Closure (ETCC) metric as
%> defined in IEEE 802.3dj for DP-16QAM coherent optical systems at 200 Gbps
%> per lane.
%>
%> The ETCC metric (DeltaRSNR_Tx) quantifies the transmitter's contribution to
%> the Required Signal-to-Noise Ratio (RSNR) penalty. It is defined as:
%>
%>   ETCC [dB] = RSNR_measured [dB] - RSNR_ref [dB]
%>
%> where:
%>   - RSNR_measured is the SNR at which the system achieves the FEC
%>     threshold BER (measured via EVM from the received symbols)
%>   - RSNR_ref is the theoretical SNR at the FEC threshold for an ideal
%>     DP-16QAM system (AWGN-limited)
%>
%> The FEC threshold BER can be configured to match the target concatenated
%> FEC scheme used in IEEE 802.3dj (default: 2e-2 for concatenated FEC with
%> inner Hamming(128,120)).
%>
%> __Signal model__
%>
%> Assumes the input signal consists of received complex symbols (one sample
%> per symbol) for two polarizations (2 columns).  The unit estimates the
%> per-polarization EVM, derives the SNR, and computes the required SNR at
%> the FEC threshold using the exact BER expression for square M-QAM under
%> AWGN.
%>
%> __BER expression for square M-QAM (AWGN, Gray-coded):__
%>
%>   BER = (1 - 1/sqrt(M)) / log2(sqrt(M)) * erfc(sqrt(3*log2(M) / (2*(M-1)) * SNR_per_bit))
%>
%> equivalently (using EsN0):
%>
%>   BER ≈ (1 - 1/sqrt(M)) / log2(sqrt(M)) * erfc(sqrt(3/(2*(M-1)) * EsN0))
%>
%> where EsN0 = (1/EVM^2).
%>
%> __Results__
%>
%> Results are stored in obj.results with fields:
%>   - evm_pol1      : EVM for polarization X [linear, normalized]
%>   - evm_pol2      : EVM for polarization Y [linear, normalized]
%>   - evm_avg       : Average EVM across polarizations [linear]
%>   - snr_db        : Estimated SNR = -20*log10(EVM) [dB, per polarization]
%>   - rsnr_meas_db  : Measured RSNR from EVM [dB]
%>   - rsnr_ref_db   : Theoretical RSNR at FEC threshold [dB]
%>   - etcc_db       : ETCC metric = RSNR_meas - RSNR_ref [dB]
%>   - pre_fec_ber   : Pre-FEC BER estimated from EVM
%>   - fec_ber_th    : FEC BER threshold used
%>
%> __Example__
%> @code
%> param.M           = 16;           % 16-QAM
%> param.fec_ber_th  = 2e-2;         % Concatenated FEC threshold
%> param.draw        = true;
%> etccMetric = ETCCMetric_v1(param);
%> etccMetric.traverse(rxSymbols);
%> disp(etccMetric.results.etcc_db)
%> @endcode
%>
%> __References__
%>
%> [1] IEEE P802.3dj, "Reference receiver design for transmitter constellation
%>     closure", fan_3dj_02a_2407, July 2024.
%> [2] IEEE P802.3dj, "Updates on ETCC specification", maniloff_3dj_01a_2411,
%>     November 2024.
%> [3] Temprana et al., "ETCC receiver", temprana_3dj_01a_2511, November 2025.
%>
%> @author Robochameleon
%> @version 1
classdef ETCCMetric_v1 < unit

    properties
        %> Number of inputs
        nInputs  = 1;
        %> Number of outputs
        nOutputs = 0;

        %> Modulation order M (default 16 for 16-QAM)
        M = 16;
        %> Pre-FEC BER threshold for FEC (default 2e-2, concatenated FEC with Hamming(128,120))
        fec_ber_th = 2e-2;
        %> Reference constellation (auto-generated from M if empty)
        constellation = [];
        %> Transmitted reference data for direct BER measurement (optional)
        TxData = [];
    end

    methods

        %> @brief Class constructor
        %>
        %> @param param.M            Modulation order [default: 16]
        %> @param param.fec_ber_th   FEC BER threshold [default: 2e-2]
        %> @param param.constellation Reference constellation [default: auto]
        %> @param param.TxData       Transmitted bits for direct BER [default: empty]
        %> @param param.draw         Enable plotting [default: true]
        %>
        %> @retval obj ETCCMetric_v1 object
        function obj = ETCCMetric_v1(param)
            if nargin < 1, param = struct(); end
            obj.M           = paramdefault(param, 'M',          16);
            obj.fec_ber_th  = paramdefault(param, 'fec_ber_th', 2e-2);
            obj.TxData      = paramdefault(param, 'TxData',     []);
            obj.draw        = paramdefault(param, 'draw',        true);
            if isempty(obj.constellation)
                obj.constellation = constref('QAM', obj.M);
                obj.constellation = obj.constellation / sqrt(pwr.meanpwr(obj.constellation));
            end
        end

        %> @brief Compute ETCC metric from received symbols
        %>
        %> @param sig  signal_interface containing received complex symbols
        %>             (1 Sa/sym, N=1 or N=2 columns for single/dual pol)
        function traverse(obj, sig)
            data = sig.getNormalized();
            nPol = sig.N;

            % Ensure unit mean power per polarization
            for k = 1:nPol
                data(:,k) = data(:,k) / sqrt(mean(abs(data(:,k)).^2));
            end

            %% EVM calculation per polarization
            evm_pol = zeros(1, nPol);
            pre_fec_ber_pol = zeros(1, nPol);
            for k = 1:nPol
                evm_pol(k) = obj.computeEVM(data(:,k));
                pre_fec_ber_pol(k) = obj.berFromEVM(evm_pol(k), obj.M);
            end

            %% SNR from EVM: SNR_EsN0 = 1/EVM^2
            snr_esn0_lin = 1 ./ (evm_pol.^2);
            snr_db_pol   = 10*log10(snr_esn0_lin);

            %% Measured RSNR: SNR at which system hits FEC BER threshold
            % We use average EVM across polarizations for RSNR_meas
            evm_avg     = mean(evm_pol);
            snr_meas_lin = 1 / evm_avg^2;
            rsnr_meas_db = 10*log10(snr_meas_lin);

            %% Reference RSNR: theoretical EsN0 required to reach fec_ber_th
            % for ideal square M-QAM under AWGN
            rsnr_ref_lin = obj.rsnrReference(obj.M, obj.fec_ber_th);
            rsnr_ref_db  = 10*log10(rsnr_ref_lin);

            %% ETCC metric
            etcc_db = rsnr_meas_db - rsnr_ref_db;

            %% Store results
            obj.results.evm_pol1     = evm_pol(1);
            if nPol > 1
                obj.results.evm_pol2 = evm_pol(2);
            else
                obj.results.evm_pol2 = NaN;
            end
            obj.results.evm_avg      = evm_avg;
            obj.results.snr_db       = snr_db_pol;
            obj.results.rsnr_meas_db = rsnr_meas_db;
            obj.results.rsnr_ref_db  = rsnr_ref_db;
            obj.results.etcc_db      = etcc_db;
            obj.results.pre_fec_ber  = mean(pre_fec_ber_pol);
            obj.results.fec_ber_th   = obj.fec_ber_th;

            %% Print results
            obj.printResults();

            %% Plot if requested
            if obj.draw
                obj.plotResults(data);
            end
        end

    end % methods

    methods (Static)

        %> @brief Compute normalized EVM from received symbols
        %>
        %> EVM is computed as the RMS of the error vector relative to
        %> the nearest ideal constellation point, normalized by the
        %> RMS of the ideal constellation.
        %>
        %> @param rx   Received symbols (complex column vector, normalized)
        %> @retval evm EVM [linear, normalized to unit mean power]
        function evm = computeEVM(rx)
            M      = round(sqrt(length(unique(round(real(rx)*4)/4 + 1j*round(imag(rx)*4)/4))));
            if M < 2, M = 4; end
            M      = 2^(2*round(log2(M)/2)); % snap to valid square QAM order
            const  = constref('QAM', M);
            const  = const / sqrt(pwr.meanpwr(const));
            % Nearest-neighbor decision
            N = length(rx);
            err_sq = zeros(N,1);
            for n = 1:N
                [~, idx] = min(abs(rx(n) - const));
                err_sq(n) = abs(rx(n) - const(idx))^2;
            end
            evm = sqrt(mean(err_sq));  % RMS error, normalized to unit const power
        end

        %> @brief BER for Gray-coded square M-QAM in AWGN from EVM
        %>
        %> Uses the closed-form BER expression:
        %>   BER = (1-1/sqrt(M))/log2(sqrt(M)) * erfc(sqrt(3/(2*(M-1)) * EsN0))
        %> where EsN0 = 1/EVM^2.
        %>
        %> @param evm   EVM [linear]
        %> @param M     Modulation order (square QAM)
        %> @retval ber  Estimated pre-FEC BER
        function ber = berFromEVM(evm, M)
            L      = sqrt(M);           % alphabet size per dimension
            EsN0   = 1 / evm^2;
            ber    = (1 - 1/L) / log2(L) * erfc(sqrt(3/(2*(M-1)) * EsN0));
        end

        %> @brief Compute reference RSNR for ideal M-QAM at a given BER threshold
        %>
        %> Solves for EsN0 such that the theoretical BER equals ber_th,
        %> using bisection over the closed-form M-QAM AWGN BER expression.
        %>
        %> @param M      Modulation order (square QAM)
        %> @param ber_th Target BER threshold
        %> @retval rsnr  Required EsN0 (linear ratio, signal energy per symbol / noise)
        function rsnr = rsnrReference(M, ber_th)
            L = sqrt(M);
            % BER(EsN0) = (1-1/L)/log2(L) * erfc(sqrt(3/(2*(M-1))*EsN0))
            % Solve for EsN0 such that BER = ber_th
            ber_fn = @(esn0) (1 - 1/L)/log2(L) * erfc(sqrt(3/(2*(M-1)) * esn0)) - ber_th;
            % Bisection bounds (linear EsN0)
            lo = 1;    % lower bound (0 dB)
            hi = 1e4;  % upper bound (40 dB)
            for iter = 1:100
                mid = (lo + hi) / 2;
                if ber_fn(mid) > 0
                    lo = mid;
                else
                    hi = mid;
                end
                if (hi - lo) / mid < 1e-8, break; end
            end
            rsnr = (lo + hi) / 2;
        end

    end % static methods

    methods (Access = private)

        %> @brief Print ETCC results to console
        function printResults(obj)
            fprintf('\n___________ ETCC Metric Results ___________\n');
            fprintf('  EVM (pol X)     : %.2f %%\n', obj.results.evm_pol1 * 100);
            if ~isnan(obj.results.evm_pol2)
                fprintf('  EVM (pol Y)     : %.2f %%\n', obj.results.evm_pol2 * 100);
            end
            fprintf('  EVM (avg)       : %.2f %%\n', obj.results.evm_avg * 100);
            fprintf('  SNR (measured)  : %.2f dB\n',  obj.results.rsnr_meas_db);
            fprintf('  RSNR (ref AWGN) : %.2f dB\n',  obj.results.rsnr_ref_db);
            fprintf('  Pre-FEC BER     : %.2e\n',      obj.results.pre_fec_ber);
            fprintf('  FEC threshold   : %.2e\n',      obj.results.fec_ber_th);
            fprintf('  -----------------------------------------\n');
            fprintf('  ETCC (DeltaRSNR): %.3f dB\n',  obj.results.etcc_db);
            fprintf('___________________________________________\n\n');
        end

        %> @brief Plot constellation and ETCC summary
        %> @param data  Received symbols (normalized)
        function plotResults(obj, data)
            nPol = size(data, 2);
            figure('Name', 'ETCC Metric');
            for k = 1:nPol
                subplot(1, nPol, k);
                plot(real(data(:,k)), imag(data(:,k)), '.', 'MarkerSize', 3);
                axis equal; grid on;
                title(sprintf('Pol %d  |  EVM = %.2f%%  |  ETCC = %.3f dB', ...
                    k, obj.results.(['evm_pol' num2str(k)]) * 100, obj.results.etcc_db));
                xlabel('In-Phase'); ylabel('Quadrature');
            end
        end

    end % private methods

end

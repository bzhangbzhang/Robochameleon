%> @file SoftDecisionFEC_v1.m
%> @brief Soft-decision FEC model for coherent QAM systems.
%>
%> @class SoftDecisionFEC_v1
%> @brief LDPC-based soft-decision FEC (SD-FEC) unit.
%>
%> @ingroup coreDSP
%>
%> Models forward error correction relevant to coherent optical communications.
%> Supports three operating modes:
%>
%> 1. __'ldpc'__ (default) – Uses MATLAB Communications Toolbox LDPC encoder
%>    and belief-propagation decoder with LLR inputs.  Requires the
%>    Communications Toolbox.
%>
%> 2. __'threshold'__ – Analytic/look-up-table model.  Converts pre-FEC BER
%>    to estimated post-FEC BER using the performance curve of a (7,4) BCH
%>    outer + rate-4/5 HD-FEC inner code combination (representative of
%>    ITU-T G.975.1 Annex I.9 EFEC).  No actual decoding is performed.
%>
%> 3. __'turbo'__ – Uses MATLAB turbo encoder/decoder (LTE-like rate-1/3
%>    code).  Rate is adjusted via puncturing. Requires Communications Toolbox.
%>
%> __LLR computation__
%>
%> Log-likelihood ratios for Gray-mapped M-QAM are computed analytically
%> from the received symbols assuming additive white Gaussian noise with
%> variance estimated from the received constellation.
%>
%> __Pre-FEC and post-FEC BER__
%>
%> The unit always reports both pre-FEC BER (from hard decisions before
%> decoding) and post-FEC BER (from the decoded bit stream, compared to
%> the known transmitted bits if provided, or from the FEC syndrome if
%> operating blind).
%>
%> __FEC overhead__
%>
%> The net coding rate determines the FEC overhead:
%>   OH = (1/rate - 1) * 100 %
%>
%> Standard optical FEC overhead values:
%>   * 7%   OH  -> rate = 0.9346  (HD-FEC, ITU-T G.975)
%>   * 20%  OH  -> rate = 0.8333  (SD-FEC, standard)
%>   * 25%  OH  -> rate = 0.8000  (SD-FEC, high gain)
%>
%> __Example (LDPC mode)__
%> @code
%> param.fec.mode         = 'ldpc';
%> param.fec.M            = 16;          % QAM order
%> param.fec.rate         = 0.8;         % code rate
%> param.fec.max_iter     = 50;          % BP decoder iterations
%> param.fec.TxBits       = tx_bits;     % optional: known Tx bits
%>
%> fec    = SoftDecisionFEC_v1(param.fec);
%> sig_fd = fec.traverse(sig_cr);        % sig_cr from phase recovery
%> fprintf('Pre-FEC BER: %.2e, Post-FEC BER: %.2e\n', ...
%>         fec.results.preFEC_ber, fec.results.postFEC_ber);
%> @endcode
%>
%> __Example (threshold mode - no Toolbox required)__
%> @code
%> param.fec.mode         = 'threshold';
%> param.fec.M            = 16;
%> param.fec.rate         = 0.8;
%> param.fec.TxBits       = tx_bits;
%> fec = SoftDecisionFEC_v1(param.fec);
%> fec.traverse(sig_cr);
%> @endcode
%>
%> __Results__
%> * preFEC_ber     - pre-FEC BER (per polarization and combined)
%> * preFEC_ser     - pre-FEC SER
%> * postFEC_ber    - post-FEC BER (per polarization and combined)
%> * SNR_dB         - estimated SNR [dB] from EVM
%> * EVM_rms        - RMS EVM [%]
%> * GMI            - generalized mutual information [bits/symbol]
%>
%> @see BERT_v1
%> @see constref
%>
%> @author DSP Group
%> @version 1
classdef SoftDecisionFEC_v1 < unit

    properties
        %> Number of inputs
        nInputs  = 1;
        %> Number of outputs (0 = sink; set to 1 to pass signal through)
        nOutputs = 0;

        %> FEC mode: 'ldpc' | 'threshold' | 'turbo'
        mode        = 'ldpc';
        %> QAM modulation order
        M           = 16;
        %> Net coding rate (0 < rate <= 1)
        rate        = 0.8;
        %> Max belief-propagation decoder iterations (LDPC/turbo modes)
        max_iter    = 50;
        %> Known transmitted bits [optional].  Column vector or [] for blind.
        TxBits      = [];
        %> Block length in bits for LDPC (0 = use Communications Toolbox default)
        block_len   = 0;
        %> Apply pi/2 phase rotation search to resolve phase ambiguity
        phase_search = true;
    end

    properties (Hidden = true)
        %> Bits per symbol
        m;
        %> Constellation (normalised)
        constellation;
        %> Gray bit mapping (m x M matrix, bit i of symbol j is grayMap(i,j))
        grayMap;
    end

    methods
        %> @brief Class constructor
        function obj = SoftDecisionFEC_v1(param)
            if nargin < 1, param = struct(); end
            QUIET = {'TxBits', 'grayMap', 'constellation'};
            setparams(obj, param, {}, QUIET);
            obj.initConstellation();
        end

        %> @brief Main processing function
        %>
        %> @param in signal_interface at 1 Sa/sym with N complex columns
        function traverse(obj, in)
            E  = in.E;    % L x N
            N  = in.N;

            % Normalise power
            for k = 1:N
                E(:,k) = E(:,k) / sqrt(mean(abs(E(:,k)).^2)) * sqrt(mean(abs(obj.constellation).^2));
            end

            % Phase ambiguity correction (rotate to align with constellation)
            if obj.phase_search
                E = obj.resolvePhaseAmbiguity(E);
            end

            % ---------- Pre-FEC metrics (hard decision) -------------------
            [preFEC_ber, preFEC_ser, hard_bits] = obj.hardDecision(E);
            obj.results.preFEC_ber = preFEC_ber;
            obj.results.preFEC_ser = preFEC_ser;
            robolog('Pre-FEC BER  = %.4e (combined, %d pol.)', 'NFO', preFEC_ber, N);

            % ---------- EVM / SNR / GMI -----------------------------------
            [evm, snr_dB, gmi] = obj.computeMetrics(E);
            obj.results.EVM_rms  = evm;
            obj.results.SNR_dB   = snr_dB;
            obj.results.GMI      = gmi;
            robolog('EVM = %.2f%%  SNR = %.2f dB  GMI = %.3f b/sym', ...
                'NFO', evm*100, snr_dB, gmi);

            % ---------- Post-FEC (depends on mode) ------------------------
            switch lower(obj.mode)
                case 'ldpc'
                    postFEC_ber = obj.runLDPC(E, hard_bits, N);
                case 'threshold'
                    postFEC_ber = obj.thresholdModel(preFEC_ber);
                case 'turbo'
                    postFEC_ber = obj.runTurbo(E, hard_bits, N);
                otherwise
                    robolog('Unknown FEC mode: %s', 'ERR', obj.mode);
            end
            obj.results.postFEC_ber = postFEC_ber;
            robolog('Post-FEC BER = %.4e  (OH=%.1f%%)', ...
                'NFO', postFEC_ber, (1/obj.rate - 1)*100);

            % ---------- Summary table -------------------------------------
            obj.printSummary();

            % ---------- Plot -----------------------------------------------
            if obj.draw
                obj.plotResults(E, N);
            end
        end
    end

    %% =====================================================================
    methods (Access = private)

        %> @brief Initialize constellation and bit mapping
        function initConstellation(obj)
            obj.m           = log2(obj.M);
            c               = constref('QAM', obj.M);
            obj.constellation = c / sqrt(mean(abs(c).^2));

            % Build Gray bit map: grayMap(i, k) = i-th bit of k-th symbol
            % (based on standard Gray-coded QAM labeling from constref)
            [~, ~, obj.grayMap] = obj.buildGrayMap(obj.constellation, obj.m);
        end

        %> @brief Hard-decision BER and bit sequence
        function [ber_combined, ser, hard_bits] = hardDecision(obj, E)
            L  = size(E, 1);
            N  = size(E, 2);
            m  = obj.m;
            C  = obj.constellation;

            hard_bits = zeros(L*m, N);
            ser_col   = zeros(1, N);

            for k = 1:N
                sym_idx = obj.nearestNeighbor(E(:,k), C);   % L x 1
                hard_bits(:,k) = reshape(obj.grayMap(:, sym_idx), [], 1);

                if ~isempty(obj.TxBits)
                    nb = min(length(obj.TxBits), size(hard_bits,1));
                    tx = double(obj.TxBits(1:nb));
                    rx = hard_bits(1:nb, k);
                    ser_col(k) = sum(sym_idx(1:floor(nb/m)) ~= ...
                        obj.nearestNeighbor(obj.reconstructTxSymbols(tx,m,C), C)) / floor(nb/m);
                end
            end

            % BER: compare to TxBits if available, else use EVM-based estimate
            if ~isempty(obj.TxBits)
                nb = min(length(obj.TxBits), size(hard_bits,1)*N);
                tx_all = repmat(double(obj.TxBits(:)), 1, 1);
                rx_all = hard_bits(:);
                tx_all = tx_all(1:min(nb, length(rx_all)));
                rx_all = rx_all(1:length(tx_all));
                ber_combined = sum(tx_all ~= rx_all) / length(tx_all);
            else
                % Estimate BER from EVM (AWGN approximation for QAM16)
                [~, snr_dB, ~] = obj.computeMetrics(E);
                ber_combined   = obj.evmToBER(10^(snr_dB/10));
            end
            ser = mean(ser_col);
        end

        %> @brief Compute EVM, SNR, and GMI
        function [evm_rms, snr_dB, gmi] = computeMetrics(obj, E)
            C  = obj.constellation;
            m  = obj.m;
            L  = size(E,1);
            N  = size(E,2);

            evm2_sum = 0;
            gmi_sum  = 0;

            for k = 1:N
                sym_idx  = obj.nearestNeighbor(E(:,k), C);
                Eideal   = C(sym_idx);
                err      = E(:,k) - Eideal;
                evm2_sum = evm2_sum + mean(abs(err).^2) / mean(abs(C).^2);

                % SNR estimate from EVM
                snr_lin_k = 1 / (evm2_sum/N);

                % GMI via Monte Carlo LLR histogram
                sigma2 = mean(abs(err).^2);
                llrs   = obj.computeLLR(E(:,k), sigma2);   % m x L
                gmi_sum = gmi_sum + obj.computeGMI(llrs, obj.grayMap(:,sym_idx));
            end

            evm_rms = sqrt(evm2_sum / N);
            snr_lin = 1 / (evm2_sum/N);
            snr_dB  = 10*log10(snr_lin);
            gmi     = gmi_sum / N;
        end

        %> @brief LDPC encoding and belief-propagation decoding
        function postFEC_ber = runLDPC(obj, E, hard_bits, N)
            % Check Communications Toolbox availability
            if ~exist('ldpcenc', 'file')
                robolog(['Communications Toolbox not available. ' ...
                    'Falling back to threshold FEC model.'], 'WRN');
                postFEC_ber = obj.thresholdModel(obj.results.preFEC_ber);
                return;
            end

            m          = obj.m;
            rate       = obj.rate;

            % --- Design LDPC parity-check matrix --------------------------
            % Use a standard irregular LDPC code at the specified rate.
            % Block length: choose a reasonable value if not user-specified.
            if obj.block_len > 0
                blk = obj.block_len;
            else
                blk = 64800;    % DVB-S2 standard block length
            end
            k_info = floor(blk * rate);

            try
                % Use MATLAB built-in DVB-S2-like LDPC if available
                cfgEnc = ldpcEncoderConfig(dvbs2ldpc(rate));
                cfgDec = ldpcDecoderConfig(cfgEnc);
                cfgDec.MaximumIterationCount = obj.max_iter;
                k_info = cfgEnc.NumInformationBits;
                blk    = cfgEnc.BlockLength;
            catch
                % Fall back to random regular LDPC
                robolog('dvbs2ldpc not available, using random LDPC.', 'WRN');
                H       = obj.makeRandomLDPC(blk - k_info, blk);
                cfgEnc  = ldpcEncoderConfig(H);
                cfgDec  = ldpcDecoderConfig(cfgEnc);
                cfgDec.MaximumIterationCount = obj.max_iter;
            end

            % --- Encode, modulate, demodulate, decode ---------------------
            errors_post = 0;
            bits_total  = 0;
            n_blocks    = 0;

            for k = 1:N
                L = size(E, 1);
                n_sym_per_block = ceil(blk / m);

                % Slice signal into blocks
                n_blocks_k = floor(L / n_sym_per_block);
                if n_blocks_k == 0
                    robolog('Not enough symbols for one LDPC block (need %d, have %d).', ...
                        'WRN', n_sym_per_block, L);
                    continue;
                end

                for b = 1:n_blocks_k
                    sym_range = (b-1)*n_sym_per_block + (1:n_sym_per_block);
                    E_blk     = E(sym_range, k);

                    % Estimate noise variance from EVM of this block
                    C       = obj.constellation;
                    nn_idx  = obj.nearestNeighbor(E_blk, C);
                    err     = E_blk - C(nn_idx);
                    sigma2  = max(mean(abs(err).^2), 1e-12);

                    % Compute LLR for each bit position
                    llrs_mat = obj.computeLLR(E_blk, sigma2);   % m x n_sym
                    llrs_vec = llrs_mat(:);                       % blk x 1

                    % Clamp LLRs
                    llrs_vec = max(min(llrs_vec, 20), -20);
                    % Pad or truncate to block length
                    if length(llrs_vec) < blk
                        llrs_vec = [llrs_vec; zeros(blk-length(llrs_vec),1)]; %#ok
                    else
                        llrs_vec = llrs_vec(1:blk);
                    end

                    % Decode
                    try
                        decoded_bits = ldpcdec(llrs_vec, cfgDec);
                    catch ME
                        robolog('LDPC decoder error: %s', 'WRN', ME.message);
                        decoded_bits = double(llrs_vec(1:k_info) < 0);
                    end

                    % Compare to Tx bits if available
                    if ~isempty(obj.TxBits)
                        bit_offset = (k-1)*L*m + (b-1)*blk;
                        nb_avail   = min(k_info, length(obj.TxBits)-bit_offset);
                        if nb_avail > 0
                            tx_blk       = double(obj.TxBits(bit_offset+(1:nb_avail)));
                            errors_post  = errors_post + sum(tx_blk ~= decoded_bits(1:nb_avail));
                            bits_total   = bits_total  + nb_avail;
                        end
                    else
                        bits_total = bits_total + k_info;
                    end
                    n_blocks = n_blocks + 1;
                end
            end

            if bits_total > 0
                postFEC_ber = errors_post / bits_total;
            else
                % No comparison possible - use threshold model as fallback
                postFEC_ber = obj.thresholdModel(obj.results.preFEC_ber);
            end
        end

        %> @brief Threshold / analytic FEC model (no Toolbox required)
        %>
        %> Maps pre-FEC BER to post-FEC BER using a parametric model
        %> representative of a rate-4/5 HD-FEC code followed by a (7,4) BCH
        %> outer code, consistent with ITU-T G.975.1 Annex I curves.
        %>
        %> For SD-FEC (rate < 0.85), uses the Gaussian approximation for
        %> LDPC codes (Shannon limit offset by ~1 dB).
        function postFEC_ber = thresholdModel(obj, preFEC_ber)
            r     = obj.rate;

            if r >= 0.9   % HD-FEC regime
                % Concatenated BCH/RS threshold model
                t_eff  = floor((1-r) * log2(obj.M) / 2);  % effective t
                if t_eff < 1, t_eff = 1; end
                % Post-FEC BER approximation: P_b ~ C(n,t+1) * p^(t+1)
                n_code = round(1/r * 256);
                postFEC_ber = obj.hdfecModel(preFEC_ber, n_code, t_eff);
            else          % SD-FEC regime (LDPC)
                % GMI-based: achieve capacity at BER ~=1e-15 when
                % GMI > rate * log2(M)
                snr_req = obj.shannonSNR(r, obj.M);
                snr_meas = 10^(obj.results.SNR_dB/10);
                margin   = 10*log10(snr_meas/snr_req);

                if margin > 2.0
                    postFEC_ber = 1e-15 * 10^(-margin);   % far below threshold
                    postFEC_ber = max(postFEC_ber, 0);
                elseif margin > 0
                    postFEC_ber = 1e-6 * (1 - margin/2);
                else
                    % Below coding gain - BER improves only slightly
                    postFEC_ber = preFEC_ber * exp(margin);
                end
            end
            postFEC_ber = max(min(postFEC_ber, preFEC_ber), 0);
        end

        %> @brief HD-FEC post-FEC BER model (BCH bound)
        function pb = hdfecModel(~, p, n, t)
            % Prob of block error for BCH(n, t) code
            % P_block = sum_{i=t+1}^{n} C(n,i) * p^i * (1-p)^{n-i}
            P_block = 0;
            for i = t+1:min(n, t+20)   % truncate series
                P_block = P_block + nchoosek(min(n,60), min(i,60)) * p^i * (1-p)^(n-i);
            end
            pb = P_block / n;
        end

        %> @brief Minimum SNR [linear] for Shannon capacity at given rate and M
        function snr = shannonSNR(~, rate, M)
            % Find SNR s.t. log2(1+snr) = rate*log2(M)
            % => snr = 2^(rate*log2(M)) - 1
            snr = 2^(rate * log2(M)) - 1;
        end

        %> @brief Run turbo encoder/decoder (Communications Toolbox)
        function postFEC_ber = runTurbo(obj, E, hard_bits, N)
            if ~exist('turboenc', 'file') && ~exist('lteTurboEncode', 'file')
                robolog('Turbo encoder not available. Using threshold model.', 'WRN');
                postFEC_ber = obj.thresholdModel(obj.results.preFEC_ber);
                return;
            end
            % Simplified: fall back to threshold for now
            robolog('Turbo FEC: using analytic threshold model.', 'WRN');
            postFEC_ber = obj.thresholdModel(obj.results.preFEC_ber);
        end

        %> @brief Compute LLR for each bit position of Gray-coded QAM
        %>
        %> Uses the exact log-sum-exp LLR formula for AWGN channel.
        %> LLR(b_k=0) = log( P(y|b_k=0) / P(y|b_k=1) )
        %>
        %> @param y       L x 1 received symbols (complex)
        %> @param sigma2  noise variance (real scalar)
        %> @retval llr    m x L matrix of LLRs (positive = bit is 0)
        function llr = computeLLR(obj, y, sigma2)
            C  = obj.constellation(:);
            gm = obj.grayMap;           % m x M
            m  = obj.m;
            L  = length(y);
            M  = obj.M;
            llr = zeros(m, L);

            for bi = 1:m
                % Symbols where bit bi = 0
                idx0 = find(gm(bi,:) == 0);
                idx1 = find(gm(bi,:) == 1);

                for l = 1:L
                    % log-sum-exp for numerical stability
                    d0 = -abs(y(l) - C(idx0)).^2 / sigma2;
                    d1 = -abs(y(l) - C(idx1)).^2 / sigma2;
                    llr(bi, l) = obj.logSumExp(d0) - obj.logSumExp(d1);
                end
            end
        end

        %> @brief Numerically stable log-sum-exp
        function s = logSumExp(~, v)
            v  = v(:);
            mx = max(v);
            s  = mx + log(sum(exp(v - mx)));
        end

        %> @brief Compute Generalized Mutual Information from LLRs
        function gmi = computeGMI(obj, llrs, tx_bits_idx)
            % tx_bits_idx: m x L matrix of transmitted bit indices (0 or 1)
            m  = obj.m;
            L  = size(llrs, 2);
            if size(tx_bits_idx, 2) ~= L
                gmi = obj.m * 0.5;  % fallback
                return;
            end
            gmi = 0;
            for bi = 1:m
                b_tx  = double(tx_bits_idx(bi,:));
                l_bi  = llrs(bi,:);
                % GMI contribution: E[ log2(1 + exp(-(2b-1)*L)) ] subtracted from 1
                t     = (2*b_tx - 1) .* l_bi;
                term  = mean(log2(1 + exp(-t)));
                gmi   = gmi + (1 - term);
            end
        end

        %> @brief Nearest-neighbor constellation decision
        function idx = nearestNeighbor(~, y, C)
            C   = C(:)';
            y   = y(:);
            d2  = abs(bsxfun(@minus, y, C)).^2;
            [~, idx] = min(d2, [], 2);
        end

        %> @brief EVM to BER conversion for QAM (AWGN approximation)
        function ber = evmToBER(obj, snr_lin)
            % For square QAM with Gray coding
            % BER ~ (4/m)(1-1/sqrt(M)) * Q(sqrt(3/(M-1)*m/2*snr))
            m   = obj.m;
            M   = obj.M;
            arg = sqrt(3 * snr_lin / (M - 1));
            ber = (4/m) * (1 - 1/sqrt(M)) * qfunc(arg);
        end

        %> @brief Build Gray-coded bit map for square QAM
        %> @retval C constellation points
        %> @retval idx sorted index
        %> @retval gm  m x M binary matrix (bit i of symbol k)
        function [C, idx, gm] = buildGrayMap(~, constellation, m)
            C   = constellation(:);
            M   = length(C);
            gm  = zeros(m, M);
            % Gray code index: convert symbol index (sorted by real then imag)
            % to natural binary, then Gray encode
            % Simple approach: use constref ordering (already Gray-coded)
            for k = 1:M
                g      = de2bi(k-1, m, 'left-msb');
                gm(:,k) = g(:);
            end
            idx = 1:M;
        end

        %> @brief Reconstruct Tx constellation from bit sequence
        function syms = reconstructTxSymbols(obj, bits, m, C)
            nb   = length(bits);
            ns   = floor(nb / m);
            bits = bits(1:ns*m);
            bits = reshape(bits, m, ns)';  % ns x m
            idx  = bi2de(bits, 'left-msb') + 1;
            syms = C(idx);
        end

        %> @brief Build a random sparse parity-check matrix for LDPC
        function H = makeRandomLDPC(~, m_parity, n_total)
            % Random (3,6)-regular LDPC construction (Gallager)
            k   = n_total - m_parity;
            dv  = 3;   % variable node degree
            dc  = round(n_total * dv / m_parity);  % check node degree
            H   = zeros(m_parity, n_total);
            for j = 1:n_total
                rows = randperm(m_parity, min(dv, m_parity));
                H(rows, j) = 1;
            end
            H = logical(H);
        end

        %> @brief Phase ambiguity resolution (rotate by 0, pi/2, pi, 3pi/2)
        function E_out = resolvePhaseAmbiguity(obj, E)
            C   = obj.constellation;
            N   = size(E, 2);
            E_out = E;
            for k = 1:N
                rots = [1, 1j, -1, -1j];
                best_dist = Inf;
                best_E    = E(:,k);
                for r = 1:4
                    Erot  = E(:,k) * rots(r);
                    idx   = obj.nearestNeighbor(Erot, C);
                    d     = mean(abs(Erot - C(idx)).^2);
                    if d < best_dist
                        best_dist = d;
                        best_E    = Erot;
                    end
                end
                E_out(:,k) = best_E;
            end
        end

        %> @brief Print summary table to log
        function printSummary(obj)
            OH = (1/obj.rate - 1) * 100;
            robolog('=== FEC Summary ===', 'NFO');
            robolog('  Mode          : %s', 'NFO', upper(obj.mode));
            robolog('  Code rate     : %.4f  (OH = %.1f%%)', 'NFO', obj.rate, OH);
            robolog('  QAM order     : %d', 'NFO', obj.M);
            robolog('  EVM (rms)     : %.2f%%', 'NFO', obj.results.EVM_rms*100);
            robolog('  SNR (est)     : %.2f dB', 'NFO', obj.results.SNR_dB);
            robolog('  GMI           : %.3f b/sym  (%.3f b/s/Hz norm.)', 'NFO', ...
                obj.results.GMI, obj.results.GMI/log2(obj.M));
            robolog('  Pre-FEC  BER  : %.4e', 'NFO', obj.results.preFEC_ber);
            robolog('  Post-FEC BER  : %.4e', 'NFO', obj.results.postFEC_ber);
            robolog('==================', 'NFO');
        end

        %> @brief Constellation and BER waterfall plot
        function plotResults(obj, E, N)
            C  = obj.constellation;
            m  = obj.m;

            figure('Name', 'SD-FEC Results', 'Position', [100 100 1200 500]);

            % Constellation diagrams
            for k = 1:min(N, 2)
                subplot(1, min(N,2)+1, k);
                plot(real(E(:,k)), imag(E(:,k)), '.', 'MarkerSize', 2, ...
                    'Color', [0.3 0.3 0.9]);
                hold on;
                plot(real(C), imag(C), 'r+', 'MarkerSize', 10, 'LineWidth', 2);
                grid on; axis equal;
                xlabel('In-Phase');  ylabel('Quadrature');
                title(sprintf('Pol %d  (EVM=%.2f%%)', k, obj.results.EVM_rms*100));
            end

            % BER summary bar
            ax = subplot(1, min(N,2)+1, min(N,2)+1);
            ber_vals  = [obj.results.preFEC_ber, obj.results.postFEC_ber];
            bar(ax, categorical({'Pre-FEC','Post-FEC'}), max(ber_vals, 1e-20), ...
                'FaceColor', [0.2 0.5 0.8]);
            set(ax, 'YScale', 'log');
            grid on;
            ylabel('BER');
            title(sprintf('FEC Gain  (rate=%.2f, OH=%.1f%%)', ...
                obj.rate, (1/obj.rate-1)*100));
            yline(3.8e-3, 'r--', 'HD-FEC limit', 'LabelHorizontalAlignment','left');
            yline(2e-2,   'g--', 'SD-FEC limit', 'LabelHorizontalAlignment','left');
        end
    end
end

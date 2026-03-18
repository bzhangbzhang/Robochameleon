%> @file BPSCarrierRecovery_v1.m
%> @brief Blind Phase Search (BPS) carrier phase recovery for M-QAM signals.
%>
%> @class BPSCarrierRecovery_v1
%> @brief Blind Phase Search carrier phase recovery.
%>
%> @ingroup coreDSP
%>
%> Implements the Blind Phase Search (BPS) algorithm for carrier phase
%> recovery in M-QAM coherent receivers, as described in:
%>
%>   T. Pfau, S. Hoffmann, R. Noe, "Hardware-Efficient Coherent Digital
%>   Receiver Concept With Feedforward Carrier Recovery for M-QAM
%>   Constellations," JLT, vol. 27, no. 8, Apr. 2009.
%>
%> The algorithm tests B uniformly spaced phase angles over the range
%> [-pi/M_sym, pi/M_sym) and for each candidate phase, sums the squared
%> Euclidean distances between the rotated received symbols and the nearest
%> constellation point over a sliding window of N_filter symbols.
%> The phase giving the minimum total distance is chosen.
%>
%> A forward-backward filter averages the phase estimates to reduce noise,
%> and an unwrapping step removes jumps of pi/2 (4-fold symmetry).
%>
%> __Phase ambiguity__
%>
%> BPS outputs a phase corrected only up to a multiple of pi/2 (for QAM16).
%> Use differential encoding at the transmitter or a phase-slip detection
%> and correction post-processing step to handle this.
%>
%> __Complexity reduction__
%>
%> Set param.speedup = true to process only the X polarization and apply
%> the same phase estimate to Y.  This halves the cost when both
%> polarizations share a common LO.
%>
%> __Example__
%> @code
%> param.bps.M           = 16;        % QAM order
%> param.bps.B           = 64;        % number of test phases
%> param.bps.N_filter    = 40;        % half-window for filtering (symbols)
%> param.bps.speedup     = false;     % independent per-pol recovery
%> param.bps.diff_decode = false;     % apply differential decoding
%>
%> bps    = BPSCarrierRecovery_v1(param.bps);
%> sig_cr = bps.traverse(sig_eq);
%> @endcode
%>
%> __Results__
%> * phaseEstimates  - L x N matrix of unwrapped phase estimates [rad]
%> * phaseStd        - standard deviation of phase noise per polarization [rad]
%>
%> @author DSP Group
%> @version 1
classdef BPSCarrierRecovery_v1 < unit

    properties
        %> Number of inputs
        nInputs  = 1;
        %> Number of outputs
        nOutputs = 1;

        %> QAM constellation order (4, 16, 64, ...)
        M           = 16;
        %> Number of test phases
        B           = 64;
        %> Half-length of the averaging window [symbols]
        N_filter    = 40;
        %> Shared phase estimate across polarizations {true|false}
        speedup     = false;
        %> Apply differential phase decoding {true|false}
        diff_decode = false;
    end

    properties (Hidden = true)
        %> Reference constellation (normalized)
        constellation;
        %> Angular step size [rad]
        dphi;
        %> Test phase vector [rad]
        test_phases;
    end

    methods
        %> @brief Class constructor
        function obj = BPSCarrierRecovery_v1(param)
            if nargin < 1, param = struct(); end
            setparams(obj, param);
            obj.initConstellation();
        end

        %> @brief Run BPS carrier phase recovery
        %>
        %> @param in signal_interface at 1 Sa/sym (output of equalizer)
        %> @retval out phase-corrected signal_interface
        function out = traverse(obj, in)
            E  = in.E;
            L  = in.L;
            N  = in.N;

            % Normalize power per polarization
            for k = 1:N
                E(:,k) = E(:,k) / sqrt(mean(abs(E(:,k)).^2));
            end

            E_out      = zeros(size(E));
            phi_est    = zeros(L, N);

            if obj.speedup && N > 1
                % Estimate phase from X only, apply to all
                robolog('BPS: shared-pol mode (X -> all).','NFO');
                phi_est_x         = obj.bpsCore(E(:,1));
                for k = 1:N
                    E_out(:,k)    = E(:,k) .* exp(-1j * phi_est_x);
                    phi_est(:, k) = phi_est_x;
                end
            else
                for k = 1:N
                    robolog('BPS: processing polarization %d/%d.','NFO', k, N);
                    phi_est_k       = obj.bpsCore(E(:,k));
                    E_out(:,k)      = E(:,k) .* exp(-1j * phi_est_k);
                    phi_est(:, k)   = phi_est_k;
                end
            end

            % Optional differential decoding (resolves pi/2 ambiguity)
            if obj.diff_decode
                E_out = obj.differentialDecode(E_out);
            end

            % Save results
            obj.results.phaseEstimates = phi_est;
            obj.results.phaseStd       = std(diff(phi_est));

            robolog('BPS complete. Phase noise std (X): %.4f mrad.', ...
                'NFO', obj.results.phaseStd(1)*1e3);

            out = in.set('E', E_out);

            if obj.draw
                obj.plotPhase(phi_est);
            end
        end
    end

    methods (Access = private)

        %> @brief Initialize reference constellation
        function initConstellation(obj)
            c = constref('QAM', obj.M);
            obj.constellation = c / sqrt(mean(abs(c).^2));

            % Angular half-range for M-QAM (4-fold rotational symmetry)
            obj.dphi        = pi / (2 * obj.B);
            obj.test_phases = ((0:obj.B-1) - floor(obj.B/2)) * obj.dphi;
        end

        %> @brief Core BPS processing for a single polarization
        %>
        %> @param E_col  L x 1 complex received signal column
        %> @retval phi   L x 1 unwrapped phase estimate [rad]
        function phi = bpsCore(obj, E_col)
            L     = length(E_col);
            B     = obj.B;
            Nf    = obj.N_filter;
            C     = obj.constellation(:);

            % ---- Phase metric computation ---------------------------------
            % d2(l, b) = |E(l)*exp(-j*theta_b) - nearest_point|^2
            % metric(b) = sum over window of d2

            % Pre-rotate all symbols for all B test phases
            % dims: L x B
            E_rot = bsxfun(@times, E_col, exp(-1j * obj.test_phases));

            % Nearest-constellation distance for each (sample, test_phase)
            % Use vectorized nearest-neighbor search
            d2 = obj.nearestDist2(E_rot, C);   % L x B

            % Sliding-window sum (forward-backward averaging)
            metric = obj.windowSum(d2, Nf);     % L x B

            % Choose best phase index per sample
            [~, b_star] = min(metric, [], 2);   % L x 1

            phi_raw = obj.test_phases(b_star(:))';  % L x 1

            % ---- Unwrap phase with pi/2 modulus ---------------------------
            phi = obj.unwrapQAM(phi_raw);
        end

        %> @brief Compute squared Euclidean distance to nearest constellation point
        %>
        %> @param E_rot  L x B matrix of rotated symbols
        %> @param C      K x 1 constellation vector
        %> @retval d2    L x B matrix of minimum squared distances
        function d2 = nearestDist2(~, E_rot, C)
            [L, B] = size(E_rot);
            K      = numel(C);
            d2     = zeros(L, B);

            % Process in blocks to limit memory usage
            block = min(B, 16);
            for b0 = 1:block:B
                bEnd = min(b0+block-1, B);
                E_blk = E_rot(:, b0:bEnd);   % L x blk

                % dist2: L x blk x K  (broadcast)
                % Minimum over K dimension
                d2_blk = inf(L, bEnd-b0+1);
                for ki = 1:K
                    d2_blk = min(d2_blk, abs(E_blk - C(ki)).^2);
                end
                d2(:, b0:bEnd) = d2_blk;
            end
        end

        %> @brief Forward-backward sliding window summation
        %>
        %> @param d2  L x B distance matrix
        %> @param Nf  half-window length
        %> @retval m  L x B smoothed metric
        function m = windowSum(~, d2, Nf)
            % Use cumsum for O(L) per column
            cs = cumsum(d2, 1);
            L  = size(d2, 1);
            m  = zeros(size(d2));
            for l = 1:L
                lo = max(1, l-Nf);
                hi = min(L, l+Nf);
                if lo == 1
                    m(l,:) = cs(hi,:);
                else
                    m(l,:) = cs(hi,:) - cs(lo-1,:);
                end
            end
        end

        %> @brief Unwrap phase with pi/2 periodicity (QAM 4-fold symmetry)
        function phi_uw = unwrapQAM(~, phi_raw)
            % Map to [-pi/4, pi/4) then unwrap modulo pi/2
            dphi_vec = diff(phi_raw);
            % Wrap each step to [-pi/4, pi/4)
            dphi_vec = mod(dphi_vec + pi/4, pi/2) - pi/4;
            phi_uw   = [phi_raw(1); phi_raw(1) + cumsum(dphi_vec)];
        end

        %> @brief Differential phase decoding for pi/2 ambiguity resolution
        function E_out = differentialDecode(~, E_in)
            % Decode differential QAM: d(n) = E(n) * conj(E(n-1)) / |E(n-1)|
            E_out = E_in;
            for k = 1:size(E_in, 2)
                E_out(2:end, k) = E_in(2:end, k) .* conj(E_in(1:end-1, k)) ...
                    ./ abs(E_in(1:end-1, k));
            end
        end

        %> @brief Plot phase trajectories
        function plotPhase(obj, phi_est)
            figure('Name', 'BPS Carrier Phase Recovery');
            N = size(phi_est, 2);
            subplot(2,1,1);
            plot(phi_est * 180/pi);
            grid on;
            xlabel('Symbol index');  ylabel('Phase [deg]');
            if N > 1
                legend(arrayfun(@(k)sprintf('Pol %d',k), 1:N, 'UniformOutput',false));
            end
            title('BPS Phase Estimate (unwrapped)');

            subplot(2,1,2);
            dphi = diff(phi_est) * 1e3;
            plot(dphi);
            grid on;
            xlabel('Symbol index');  ylabel('\Delta\phi [mrad]');
            title('Differential Phase (phase noise)');
        end
    end
end

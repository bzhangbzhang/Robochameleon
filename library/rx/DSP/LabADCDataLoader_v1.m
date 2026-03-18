%> @file LabADCDataLoader_v1.m
%> @brief Load lab-captured ADC raw data for coherent dual-polarization receivers.
%>
%> @class LabADCDataLoader_v1
%> @brief Load lab-captured ADC raw data and construct a signal_interface.
%>
%> @ingroup coreDSP
%>
%> Loads raw digitized I/Q waveform data captured by a real-time oscilloscope
%> or sampling oscilloscope used as ADC backend for a dual-polarization
%> coherent receiver.  The unit accepts several common storage formats and
%> assembles the four channels (XI, XQ, YI, YQ) into a two-column complex
%> baseband signal_interface compatible with the rest of the Robochameleon
%> DSP pipeline.
%>
%> __Supported file formats__
%>
%> | Format   | Description |
%> |----------|-------------|
%> | mat      | MATLAB .mat file.  Variable names are resolved via param.varNames. |
%> | csv      | Four-column ASCII CSV (XI, XQ, YI, YQ per row). |
%> | bin      | Raw binary double (float64) interleaved XI,XQ,YI,YQ per sample. |
%> | bin_float| Raw binary single (float32) interleaved XI,XQ,YI,YQ per sample. |
%>
%> __Signal layout__
%>
%> The output signal_interface has two complex columns:
%>   * Column 1: X polarization  = XI + j*XQ
%>   * Column 2: Y polarization  = YI + j*YQ
%>
%> __Example__
%> @code
%> param.loader.filename     = 'adc_capture.mat';
%> param.loader.format       = 'mat';
%> param.loader.varNames     = {'ch1','ch2','ch3','ch4'};  % XI,XQ,YI,YQ
%> param.loader.Fs           = 80e9;    % ADC sample rate [Hz]
%> param.loader.Rs           = 32e9;    % Symbol rate [Baud]
%> param.loader.Fc           = 193.1e12;% Optical carrier frequency [Hz]
%> param.loader.normalize    = true;    % Normalize each channel to unit power
%> param.loader.maxSamples   = 2^18;    % Truncate to this many samples (0 = all)
%>
%> loader = LabADCDataLoader_v1(param.loader);
%> sig    = loader.traverse();
%> @endcode
%>
%> @author DSP Group
%> @version 1
classdef LabADCDataLoader_v1 < unit

    properties
        %> Number of inputs (none - data is loaded from file)
        nInputs  = 0;
        %> Number of outputs
        nOutputs = 1;

        %> Path to data file
        filename  = '';
        %> File format {'mat' | 'csv' | 'bin' | 'bin_float'}
        format    = 'mat';
        %> Variable names in .mat file {XI_var, XQ_var, YI_var, YQ_var}
        varNames  = {'ch1','ch2','ch3','ch4'};
        %> ADC sample rate [Hz]
        Fs        = 80e9;
        %> Symbol rate [Baud]
        Rs        = 32e9;
        %> Optical carrier frequency [Hz] (0 for baseband)
        Fc        = 0;
        %> Normalize each channel to zero-mean, unit variance {true|false}
        normalize = true;
        %> Maximum number of samples to load (0 = load all)
        maxSamples = 0;
        %> Channel ordering: 'XIYIXQYQ' swaps I/Q column ordering
        channelOrder = 'XIQYIQ';   % default: col1=XI, col2=XQ, col3=YI, col4=YQ
    end

    methods
        %> @brief Class constructor
        %>
        %> @param param Parameter structure (fields map to class properties)
        function obj = LabADCDataLoader_v1(param)
            if nargin < 1, param = struct(); end
            QUIET = {'varNames'};
            setparams(obj, param, {}, QUIET);
        end

        %> @brief Load ADC data and return signal_interface
        %>
        %> @retval out signal_interface with two complex columns (X-pol, Y-pol)
        function out = traverse(obj)
            robolog('Loading ADC data from: %s', 'NFO', obj.filename);

            % ---- Load raw channels ----------------------------------------
            [XI, XQ, YI, YQ] = obj.loadChannels();

            % ---- Truncate --------------------------------------------------
            if obj.maxSamples > 0
                N = min(obj.maxSamples, length(XI));
                XI = XI(1:N);  XQ = XQ(1:N);
                YI = YI(1:N);  YQ = YQ(1:N);
            end

            % ---- Normalize -------------------------------------------------
            if obj.normalize
                XI = obj.normChannel(XI);
                XQ = obj.normChannel(XQ);
                YI = obj.normChannel(YI);
                YQ = obj.normChannel(YQ);
            end

            % ---- Assemble complex baseband ---------------------------------
            Ex = XI(:) + 1j*XQ(:);
            Ey = YI(:) + 1j*YQ(:);
            E  = [Ex, Ey];

            % ---- Build signal_interface ------------------------------------
            P   = pwr(Inf, {mean(abs(E(:,1)).^2), 'W'});
            out = signal_interface(E, struct('Fs', obj.Fs, 'Rs', obj.Rs, ...
                                             'Fc', obj.Fc, 'P',  P));

            robolog('Loaded %d samples, Fs=%.3g GHz, Rs=%.3g GBd, Nss=%.2f', ...
                'NFO', out.L, obj.Fs/1e9, obj.Rs/1e9, out.Fs/out.Rs);
        end
    end

    methods (Access = private)

        %> @brief Load four raw ADC channels from file
        function [XI, XQ, YI, YQ] = loadChannels(obj)
            switch lower(obj.format)
                case 'mat'
                    [XI, XQ, YI, YQ] = obj.loadMat();
                case 'csv'
                    [XI, XQ, YI, YQ] = obj.loadCSV();
                case {'bin','bin_float'}
                    [XI, XQ, YI, YQ] = obj.loadBin();
                otherwise
                    robolog('Unknown format ''%s''. Supported: mat, csv, bin, bin_float.', ...
                        'ERR', obj.format);
            end
            % Ensure column vectors
            XI = XI(:);  XQ = XQ(:);
            YI = YI(:);  YQ = YQ(:);
        end

        %> @brief Load channels from a MATLAB .mat file
        function [XI, XQ, YI, YQ] = loadMat(obj)
            if ~exist(obj.filename, 'file')
                robolog('File not found: %s', 'ERR', obj.filename);
            end
            S = load(obj.filename);
            vn = obj.varNames;
            if numel(vn) ~= 4
                robolog('varNames must have exactly 4 entries for XI,XQ,YI,YQ.', 'ERR');
            end
            XI = double(S.(vn{1}));
            XQ = double(S.(vn{2}));
            YI = double(S.(vn{3}));
            YQ = double(S.(vn{4}));
        end

        %> @brief Load channels from a CSV file (columns: XI XQ YI YQ)
        function [XI, XQ, YI, YQ] = loadCSV(obj)
            if ~exist(obj.filename, 'file')
                robolog('File not found: %s', 'ERR', obj.filename);
            end
            D  = dlmread(obj.filename, ',');
            if size(D, 2) < 4
                robolog('CSV must have at least 4 columns (XI,XQ,YI,YQ).', 'ERR');
            end
            XI = double(D(:,1));
            XQ = double(D(:,2));
            YI = double(D(:,3));
            YQ = double(D(:,4));
        end

        %> @brief Load channels from a raw binary file (interleaved: XI XQ YI YQ ...)
        function [XI, XQ, YI, YQ] = loadBin(obj)
            if ~exist(obj.filename, 'file')
                robolog('File not found: %s', 'ERR', obj.filename);
            end
            if strcmpi(obj.format, 'bin_float')
                prec = 'single';
            else
                prec = 'double';
            end
            fid = fopen(obj.filename, 'rb');
            raw = fread(fid, Inf, prec);
            fclose(fid);
            raw  = double(raw(:));
            nSam = floor(length(raw)/4);
            raw  = raw(1:4*nSam);
            XI = raw(1:4:end);
            XQ = raw(2:4:end);
            YI = raw(3:4:end);
            YQ = raw(4:4:end);
        end

        %> @brief Normalize a channel to zero-mean, unit variance
        function y = normChannel(~, x)
            x = x - mean(x);
            s = std(x);
            if s > 0
                y = x / s;
            else
                y = x;
                robolog('Channel has zero variance - skipping normalization.', 'WRN');
            end
        end
    end
end

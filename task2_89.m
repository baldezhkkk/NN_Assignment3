% 1. Підготовка даних та створення PNN
chars = [
'01110100011000111111100011000110001'; % A
'11110100011000111110100011000111110'; % B
'01110100011000010000100001000101110'; % C
'11110100011000110001100011000111110'; % D
'11111100001000011110100001000011111'; % E
'11111100001000011110100001000010000'; % F
'01110100011000010111100011000101110'; % G
'10001100011000111111100011000110001'; % H
'01110001000010000100001000010001110'; % I
'00011000010000100001100011000101110'; % J
'10001100101010011000101001001010001'; % K
'10000100001000010000100001000011111'; % L
'10001110111010110001100011000110001'; % M
'10001110011010110011100011000110001'; % N
'01110100011000110001100011000101110'; % O
'11110100011000111110100001000010000'; % P
'01110100011000110001101011001001101'; % Q
'11110100011000111110101001001010001'; % R
'01110100011000001110000011000101110'; % S
'11111001000010000100001000010000100'; % T
'10001100011000110001100011000101110'; % U
'10001100011000110001100010101000100'; % V
'10001100011000110101101011101110001'; % W
'10001100010101000100010101000110001'; % X
'10001100010101000100001000010000100'; % Y
'11111000010001000100010001000011111'  % Z
];

alphabet      = (chars' - '0');  % 35×26
targets       = eye(26);         % 26×26 one-hot
letter_names  = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

% Spread = 0.1 (значення за замовчуванням у методичці для newpnn)
pnn_spread = 0.1;
net_pnn    = newpnn(alphabet, targets, pnn_spread);

fprintf('PNN створено: %d нейронів у прихованому шарі.\n', ...
    net_pnn.layers{1}.size);

% 2. Дослідження стійкості PNN до шуму
sigma_levels     = 0 : 0.05 : 0.5;
mean_errors_norm = zeros(size(sigma_levels));   % евклідова норма (основна метрика)
pnn_accuracy     = zeros(size(sigma_levels));   % точність у % (додаткова інформація)
trials_per_letter = 10;

[~, target_idx] = max(targets);   % індекс правильного класу для кожної літери

for i = 1:length(sigma_levels)
    sigma          = sigma_levels(i);
    total_error    = 0;
    correct_count  = 0;

    for c = 1:26
        for trial = 1:trials_per_letter
            % Гаусівський шум з обмеженням [-1, 1] (умова завдання)
            noise_vec = sigma * randn(35, 1);
            noise_vec = max(min(noise_vec, 1), -1);   % clipping

            noisy_input = alphabet(:, c) + noise_vec;
            y_out       = net_pnn(noisy_input);

            % Основна метрика: евклідова норма різниці з еталоном
            total_error = total_error + norm(targets(:, c) - y_out);

            % Додаткова метрика: правильність класифікації
            [~, predicted_idx] = max(y_out);
            if predicted_idx == target_idx(c)
                correct_count = correct_count + 1;
            end
        end
    end

    total_trials         = 26 * trials_per_letter;
    mean_errors_norm(i)  = total_error   / total_trials;
    pnn_accuracy(i)      = correct_count / total_trials * 100;
end

%% Виведення результатів у консоль
fprintf('\n--- Стійкість PNN до шуму (newpnn) ---\n');
fprintf('%-12s | %-28s | %s\n', 'Рівень σ', 'Середня евклідова норма', 'Точність (%)');
fprintf('%s\n', repmat('-', 1, 58));
for i = 1:length(sigma_levels)
    fprintf('σ = %.2f     | %-28.4f | %.1f%%\n', ...
        sigma_levels(i), mean_errors_norm(i), pnn_accuracy(i));
end

%% Графіки

% Графік 1: Евклідова норма (основна вимога п. 9)
figure('Name', 'Стійкість PNN — евклідова норма', 'NumberTitle', 'off');
plot(sigma_levels, mean_errors_norm, 'b-o', 'LineWidth', 2, 'MarkerFaceColor', 'b');
title('Стійкість PNN до шуму — середня евклідова норма');
xlabel('Стандартне відхилення шуму (σ)');
ylabel('Середня евклідова норма помилки');
grid on;

% Графік 2: Точність у % (додатково, для наочності)
figure('Name', 'Стійкість PNN — точність класифікації', 'NumberTitle', 'off');
plot(sigma_levels, pnn_accuracy, 'r-^', 'LineWidth', 2, 'MarkerFaceColor', 'r');
title('Вплив рівня шуму на точність розпізнавання (PNN)');
xlabel('Стандартне відхилення шуму (σ)');
ylabel('Точність розпізнавання (%)');
ylim([0 105]);
grid on;

% 1. Формування навчальної вибірки
x1_train = -3 : 0.5 : 3;    % 13 значень
x2_train = -2 : 0.5 : 2;    % 9  значень  → 117 пар загалом
[X1_tr, X2_tr] = meshgrid(x1_train, x2_train);

P_train = [X1_tr(:)'; X2_tr(:)'];
T_train = 2 * exp(2 - 5 * X1_tr(:)'.^2) + 5 * (X1_tr(:)' - X2_tr(:)'.^2);

rbf_spread   = 1.0;
max_neurons  = size(P_train, 2);   % верхня межа = кількість навчальних точок

% 2. Залежність кількості нейронів від заданої точності
target_errors = [0.1, 0.01, 0.001];
neurons_req   = zeros(size(target_errors));

fprintf('\n--- Дослідження RBF-мережі: нейрони vs точність ---\n');
fprintf('%-20s | %-20s | %s\n', 'Цільова похибка', 'Нейронів створено', 'Досягнуто goal?');
fprintf('%s\n', repmat('-', 1, 60));

for k = 1:length(target_errors)
    net_temp = newrb(P_train, T_train, target_errors(k), rbf_spread, max_neurons, 25);
    neurons_req(k) = net_temp.layers{1}.size;
    
    % Перевірка: чи мережа реально досягла цілі
    mse_achieved = mse(net_temp, P_train, T_train);
    reached = mse_achieved <= target_errors(k);
    
    % Простий і надійний вибір тексту
    if reached
        status_str = 'ТАК';
    else
        status_str = 'НІ ';
    end
    
    fprintf('goal = %-14.3f | %-20d | %s (MSE=%.5f)\n', ...
        target_errors(k), neurons_req(k), status_str, mse_achieved);
end

% 3. Графік: кількість нейронів від цільової похибки
figure('Name', 'Нейрони vs точність (RBF)', 'NumberTitle', 'off');
plot(target_errors, neurons_req, 'm-o', 'LineWidth', 2, 'MarkerFaceColor', 'm');
set(gca, 'XDir', 'reverse', 'XScale', 'log');
title('Кількість нейронів залежно від цільової похибки');
xlabel('Допустима похибка (goal, log-шкала)');
ylabel('К-ть нейронів у прихованому шарі');
grid on;

%П 4. Тестова вибірка (крок 0.25 — вдвічі щільніше)
x1_test = -3 : 0.25 : 3;
x2_test = -2 : 0.25 : 2;
[X1_ts, X2_ts] = meshgrid(x1_test, x2_test);

P_test       = [X1_ts(:)'; X2_ts(:)'];
T_test_exact = 2 * exp(2 - 5 * X1_ts(:)'.^2) + 5 * (X1_ts(:)' - X2_ts(:)'.^2);

%% 4. Фінальна мережа (goal = 0.001) та апроксимація
net_rbf      = newrb(P_train, T_train, 0.001, rbf_spread, max_neurons, 25);
Y_test_pred  = net_rbf(P_test);

%% 5. Масив помилок апроксимації
errors = T_test_exact - Y_test_pred;

fprintf('\nМаксимальна помилка апроксимації: %.5f\n', max(abs(errors)));
fprintf('Середня помилка апроксимації:     %.5f\n', mean(abs(errors)));

%% 6. Відновлення форми та побудова графіків
Y_surf   = reshape(Y_test_pred, size(X1_ts));
Err_surf = reshape(errors,      size(X1_ts));

figure('Name', 'Апроксимація RBF', 'NumberTitle', 'off');

subplot(1, 2, 1);
surf(X1_ts, X2_ts, Y_surf);
title('Апроксимована функція (RBF, newrb)');
xlabel('x_1'); ylabel('x_2'); zlabel('f(x_1,x_2)');
colormap(gca, parula); shading interp;

subplot(1, 2, 2);
surf(X1_ts, X2_ts, Err_surf);
title('Похибка апроксимації (f_{формула} - f_{мережа})');
xlabel('x_1'); ylabel('x_2'); zlabel('Похибка');
colormap(gca, hot); shading interp;

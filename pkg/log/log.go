// Package log 提供基于 ANSI 转义码的彩色终端日志输出。
// 按级别区分颜色：Info(青色)、Warn(黄色)、Error(红色)、Step(绿色)。
// 使用 fmt.Printf 直接输出到 stdout，不依赖第三方日志库，保持教学项目的简洁性。
package log

import "fmt"

// ANSI 转义码常量
const (
	reset  = "\033[0m"
	bold   = "\033[1m"
	red    = "\033[31m"
	green  = "\033[32m"
	yellow = "\033[33m"
	blue   = "\033[34m"
	cyan   = "\033[36m"
	gray   = "\033[90m"
)

// Info 输出信息级别日志（青色）
func Info(msg string) {
	fmt.Printf("%s[INFO]%s %s\n", cyan, reset, msg)
}

// Warn 输出警告级别日志（黄色）
func Warn(msg string) {
	fmt.Printf("%s[WARN]%s %s\n", yellow, reset, msg)
}

// Error 输出错误级别日志（红色）
func Error(msg string) {
	fmt.Printf("%s[ERROR]%s %s\n", red, reset, msg)
}

// Step 输出步骤日志（绿色，带箭头缩进）
func Step(msg string) {
	fmt.Printf("%s  →%s %s\n", green, reset, msg)
}

// Dim 输出灰色弱化日志（用于辅助信息）
func Dim(msg string) {
	fmt.Printf("%s  %s%s\n", gray, msg, reset)
}

// Header 输出带框线的标题（蓝色加粗）
func Header(title string) {
	fmt.Println()
	fmt.Printf("%s╔════════════════════════════════════════╗%s\n", bold+blue, reset)
	fmt.Printf("%s║%s     %s          %s║%s\n", bold+blue, reset, title, bold+blue, reset)
	fmt.Printf("%s╚════════════════════════════════════════╝%s\n", bold+blue, reset)
	fmt.Println()
}

// Blank 输出空行
func Blank() {
	fmt.Println()
}

#include "net.hpp"

#include <string_view>
#include <iostream>
#include <cstdlib>


// constexpr std::string_view title = " step | current LFSR | delta_t | float val\n---------------------------------------------\n";


int main(int argc, char* argv[])
{
	if (argc > 5)
	{
		std::cerr << "Too many arguments!\n";
		return 1;
	}

	if (argc == 2 && std::string_view{ argv[1] } == "--version")
	{
		std::cout << Net::VERSION << "\n";
		return 0;
	}

	std::string_view filename = std::string_view{ "XORGate.ini" };
	size_t EXP				  = 15;
	float LEARN_RATE		  = 0.05f;
	float THRESHOLD			  = 0.005f;


	// FILENAME
	if (argc >= 2)
	{
		if (argv[1] == nullptr)
		{
			std::cerr << "Too many arguments!\n";
			return 1;
		}

		filename = std::string_view{ argv[1] };
	}

	// MAX_EPOCH
	if (argc >= 3)
	{
		errno	  = 0;
		char* end = nullptr;
		EXP		  = std::strtol(argv[2], &end, 10);

		if (*end != '\0')
		{
			std::cerr << "Unexpected characters after number: " << end << "\n";
			return 1;
		}

		if (errno == ERANGE)
		{
			std::cerr << "Value outside the long range\n";
			return 1;
		}

		if (EXP < 0 || EXP > 40)
		{
			std::cerr << "Exponent outside the permitted range\n";
			return 1;
		}
	}

	// THRESHOLD
	if (argc >= 4)
	{
		char* end	  = nullptr;
		const float v = std::strtof(argv[3], &end);
		if (end != argv[3] && *end == '\0' && v >= 0.0f && v <= 0.5f)
		{
			THRESHOLD = v;
		}
	}

	// LEARNING_RATE
	if (argc == 5)
	{
		char* end	  = nullptr;
		const float v = std::strtof(argv[4], &end);
		if (end != argv[4] && *end == '\0' && v > 0.0f && v <= 0.5f)
		{
			LEARN_RATE = v;
		}
	}

	Net net(filename, EXP, THRESHOLD, LEARN_RATE);

	// =============================================================

	// RandomDevice::LFSR lfsr;

	// std::cout << title;
	// for (int i = 0; i < 32; ++i)
	// {
	// 	// const auto val	   = lfsr.next_galois32();
	// 	const auto val	   = lfsr.next_lfsr32();
	// 	const auto delta_t = lfsr.elapsed_ns();
	// 	std::cout << std::format(" {:>4} | {:>11}  |  {:>6} | {:.5}\n", i, val, delta_t, lfsr.to_signed_float(val));
	// }

	// =============================================================

	return 0;
}

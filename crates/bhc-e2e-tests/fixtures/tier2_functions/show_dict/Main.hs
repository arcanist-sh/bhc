-- Show at type variables through descriptor-backed dictionaries
-- (spec/BHC-BRIEF-0011): library Show a => functions, showsPrec as a value,
-- a compound type with a variable, a user-class instance with a Show context.
import Lib

data P = P Int Double deriving Show

local :: Show a => a -> a -> String
local x y = shows x (' ' : show y)

main :: IO ()
main = do
  putStrLn (angle (2.5 :: Double))
  putStrLn (angle "s")
  putStrLn (angle (Just (1 :: Int, 'c')))
  putStrLn (viaShowsPrec 11 (Just (-3 :: Int)) "")
  putStrLn (showsNested [Just 1.5, Nothing :: Maybe Double])
  putStrLn (gshow (Box (P 1 2.5)))
  putStrLn (gshow (Box [True]))
  putStrLn (local 'x' 'y')

{-# LANGUAGE MagicHash, TypeFamilies #-}
-- ghc-bignum's Integer constructors (partial views) and Natural, text's
-- Text/Array representation (a view), data-family instance constructors
-- (nullary, used as values), Set.foldl', StableName, isIEEE and friends.
module Main where

import qualified Data.Set as Set
import qualified Data.Text as T
import qualified Data.Text.Array as TA
import qualified Data.Text.Internal as T
import Data.Kind (Type)
import GHC.Num.BigNat (bigNatToWords#)
import GHC.Num.Integer (Integer (..))
import GHC.Num.Natural (Natural (..), naturalFromInteger, naturalToInteger)
import System.Mem.StableName

classify :: Integer -> String
classify (IS n) = "IS " ++ show n
classify (IP bn) = "IP " ++ show (length (bigNatToWords# bn))
classify (IN bn) = "IN " ++ show (length (bigNatToWords# bn))

data Zero
data family Args a :: Type
data instance Args Zero = Args0 | ArgsN Int

argsVal :: Args Zero
argsVal = Args0

count :: Args Zero -> Int
count Args0 = 0
count (ArgsN n) = n

main :: IO ()
main = do
  print (map classify [5, -7, 2 ^ 70, negate (2 ^ 130)])
  print (case 2 ^ 70 + 3 :: Integer of IP bn -> IP bn == 2 ^ 70 + 3; _ -> False)
  let n = naturalFromInteger 12
  print (naturalToInteger n, case n of NS w -> w; NB _ -> 0)
  print (naturalFromInteger (2 ^ 80), case naturalFromInteger (2 ^ 80) of NB _ -> "NB"; NS _ -> "NS")
  case T.pack "h\233llo" of
    T.Text arr off len -> print (off, len, TA.unsafeIndex arr 1, T.Text arr 1 2 == T.pack "\233")
  print (count argsVal, count (ArgsN 4))
  print (Set.foldl' (flip (:)) [] (Set.fromList "cab"))
  let xs = [1, 2, 3 :: Int]
  a <- makeStableName xs
  b <- makeStableName xs
  print (a == b, hashStableName a == hashStableName b)
  print (isIEEE (1.5 :: Double), isNegativeZero (-0.0 :: Double), isDenormalized (5.0e-324 :: Double))

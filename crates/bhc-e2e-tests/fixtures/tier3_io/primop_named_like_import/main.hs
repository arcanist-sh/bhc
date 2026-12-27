import Data.Bits
import qualified Data.List.NonEmpty as NE
main :: IO ()
main = print (xor (12 :: Int) 10, NE.xor (True NE.:| [True]), NE.length (1 NE.:| [2]))

-- A container module's own `length`, imported unqualified with the
-- Prelude's hidden, keeps its own type (os-string's
-- `import Data.ByteString.Short.Internal (ShortByteString (..), length)`).
import Data.ByteString.Short (ShortByteString, length, pack)
import GHC.Exts
import Prelude hiding (length)
import qualified Data.List as List

size :: ShortByteString -> Int
size sbs = length sbs

main :: IO ()
main = do
  print (size (pack [1, 2, 3]))
  print (List.length "abcd")

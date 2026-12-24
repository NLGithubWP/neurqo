SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=7 AND p.Score<=-1 AND u.CreationDate>='2014-09-11 00:59:41'::timestamp;

SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=16 AND u.CreationDate>='2014-08-08 05:55:49'::timestamp;
